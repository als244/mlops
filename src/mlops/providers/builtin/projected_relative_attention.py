"""Bound the query-relative bias and its gradient by processing independent GQA groups."""

from collections.abc import Iterator

import torch

from ...dispatch.costs import flop_formula
from .relative_attention import (
    _attention_flops,
    _fused_backward,
    _validate,
    relative_gqa_fused,
)


def _groups(q, k, groups_per_chunk: int) -> Iterator[tuple[slice, slice]]:
    heads, groups = q.shape[1], k.shape[1]
    repeat = heads // groups
    for start in range(0, groups, groups_per_chunk):
        end = min(start + groups_per_chunk, groups)
        yield slice(start * repeat, end * repeat), slice(start, end)


def _check(q, k, v, relative, projection, sink, positions, window, groups_per_chunk):
    # Check the complete set of heads before slicing. Slices can discard an
    # extra value or sink head and leave its backward result unwritten.
    _validate(q, k, v, relative, sink, positions, window)
    if groups_per_chunk < 1:
        raise ValueError("head chunk size must be positive")
    if (
        projection.ndim != 2
        or relative.shape[-1] != projection.shape[0]
        or projection.shape[1] < 1
    ):
        raise ValueError(
            "relative features must match the query and projection geometry"
        )
    if projection.device != q.device or projection.dtype != q.dtype:
        raise ValueError(
            "relative features and projection must match the query device and dtype"
        )


@torch.library.custom_op("mlops::projected_relative_gqa", mutates_args=())
def projected_relative_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    relative: torch.Tensor,
    projection: torch.Tensor,
    sink: torch.Tensor,
    positions: torch.Tensor,
    window: int,
    groups_per_chunk: int,
) -> torch.Tensor:
    """Project relative features for one group of heads at a time over the full sequence."""
    _check(q, k, v, relative, projection, sink, positions, window, groups_per_chunk)
    out = q.new_empty(q.shape)
    for h, g in _groups(q, k, groups_per_chunk):
        profile = relative[:, h] @ projection
        out[:, h].copy_(
            relative_gqa_fused(
                q[:, h], k[:, g], v[:, g], profile, sink[:, h], positions, window
            )
        )
        del profile
    return out


@projected_relative_gqa.register_fake
def _fake(q, k, v, relative, projection, sink, positions, window, groups_per_chunk):
    _check(q, k, v, relative, projection, sink, positions, window, groups_per_chunk)
    return q.new_empty(q.shape)


@torch.library.custom_op(
    "mlops::projected_relative_gqa_backward",
    mutates_args=(),
    schema=(
        "(Tensor grad, Tensor q, Tensor k, Tensor v, Tensor relative, Tensor projection, "
        "Tensor sink, Tensor positions, SymInt window, SymInt groups_per_chunk, bool need_projection) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor?, Tensor)"
    ),
)
def _backward(
    grad: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    relative: torch.Tensor,
    projection: torch.Tensor,
    sink: torch.Tensor,
    positions: torch.Tensor,
    window: int,
    groups_per_chunk: int,
    need_projection: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
]:
    _check(q, k, v, relative, projection, sink, positions, window, groups_per_chunk)
    dq, dk, dv, dr, ds = (x.new_empty(x.shape) for x in (q, k, v, relative, sink))
    acc_dtype = torch.float32 if projection.element_size() < 4 else projection.dtype
    dw = torch.zeros_like(projection, dtype=acc_dtype) if need_projection else None
    for h, g in _groups(q, k, groups_per_chunk):
        features = relative[:, h]
        profile = features @ projection
        qg, kg, vg, dp, sg = _fused_backward(
            grad[:, h],
            q[:, h],
            k[:, g],
            v[:, g],
            profile,
            sink[:, h],
            positions,
            window,
            True,
        )
        del profile
        dq[:, h].copy_(qg)
        dk[:, g].copy_(kg)
        dv[:, g].copy_(vg)
        ds[:, h].copy_(sg)
        token_dp = dp.transpose(1, 2)
        dr[:, h].copy_((token_dp @ projection.T).transpose(1, 2))
        if dw is not None:
            rows = features.transpose(1, 2).reshape(-1, features.shape[-1])
            derivatives = token_dp.view(-1, dp.shape[-1])
            if rows.is_cuda and rows.dtype in (torch.float16, torch.bfloat16):
                dw.add_(torch.mm(rows.T, derivatives, out_dtype=acc_dtype))
            else:
                dw.addmm_(rows.T.to(acc_dtype), derivatives.to(acc_dtype))
            del rows, derivatives
        del qg, kg, vg, dp, token_dp, sg
    return dq, dk, dv, dr, None if dw is None else dw.to(projection.dtype), ds


@_backward.register_fake
def _fake_backward(
    grad,
    q,
    k,
    v,
    relative,
    projection,
    sink,
    positions,
    window,
    groups_per_chunk,
    need_projection,
):
    dq, dk, dv, dr, ds = (x.new_empty(x.shape) for x in (q, k, v, relative, sink))
    return (
        dq,
        dk,
        dv,
        dr,
        projection.new_empty(projection.shape) if need_projection else None,
        ds,
    )


def _context(ctx, inputs, output):
    *tensors, ctx.window, ctx.groups_per_chunk = inputs
    ctx.save_for_backward(*tensors)


def _autograd(ctx, grad):
    grads = _backward(
        grad,
        *ctx.saved_tensors,
        ctx.window,
        ctx.groups_per_chunk,
        ctx.needs_input_grad[4],
    )
    return *grads, None, None, None


projected_relative_gqa.register_autograd(_autograd, setup_context=_context)


@flop_formula(projected_relative_gqa)
def _forward_cost(
    q,
    k,
    v,
    relative,
    projection,
    sink,
    positions,
    window,
    groups_per_chunk,
    out_val=None,
):
    return _attention_flops(q, k, window) + 2 * relative.numel() * projection.shape[1]


@flop_formula(_backward)
def _backward_cost(
    grad,
    q,
    k,
    v,
    relative,
    projection,
    sink,
    positions,
    window,
    groups_per_chunk,
    need_projection,
    out_val=None,
):
    return (
        _attention_flops(q, k, window, backward=True)
        + (2 + int(need_projection)) * 2 * relative.numel() * projection.shape[1]
    )
