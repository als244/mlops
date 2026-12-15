"""Fused BF16 expert gate/up on a token slice with an explicit routing map."""

from __future__ import annotations

import torch

from ...dispatch.costs import flop_formula
from ...expert_parallel.parameters import BF16ComputeWeight, dispatch_bf16_storage
from ..moe_common import requested, skipped_gradient
from .moe import up_backward, up_projection


@torch.library.custom_op("mlops::sonicmoe_up_fwd", mutates_args=())
def project(
    x: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    gather: torch.Tensor,
    reverse: torch.Tensor,
    top_k: int,
    grad_dtype: torch.dtype | None,
    swiglu_limit: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather directly into the GEMM and also return its SwiGLU epilogue."""
    return up_projection(x, weight, offsets, gather, limit=swiglu_limit)


@project.register_fake
def _project_fake(x, weight, offsets, gather, reverse, top_k, grad_dtype, swiglu_limit):
    rows, packed = gather.numel(), weight.shape[1]
    return x.new_empty((rows, packed)), x.new_empty((rows, packed // 2))


@torch.library.custom_op("mlops::sonicmoe_up_bwd", mutates_args=())
def backward(
    dh: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    gather: torch.Tensor,
    reverse: torch.Tensor,
    top_k: int,
    grad_dtype: torch.dtype | None,
    need_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dx, dw = up_backward(
        x,
        weight,
        dh,
        offsets,
        gather,
        reverse,
        top_k,
        grad_dtype,
        need_weight=need_weight,
    )
    return dx, dw if need_weight else skipped_gradient(weight, grad_dtype)


@backward.register_fake
def _backward_fake(
    dh, x, weight, offsets, gather, reverse, top_k, grad_dtype, need_weight
):
    dw = (
        torch.empty_like(weight, dtype=grad_dtype)
        if need_weight
        else skipped_gradient(weight, grad_dtype)
    )
    return torch.empty_like(x), dw


def _context(ctx, inputs, output):
    x, weight, offsets, gather, reverse, ctx.top_k, ctx.grad_dtype, _ = inputs
    ctx.save_for_backward(x, weight, offsets, gather, reverse)
    # The down VJP fuses the SwiGLU derivative and returns dh directly.
    ctx.mark_non_differentiable(output[1])
    ctx.set_materialize_grads(False)


def _autograd(ctx, dh, _da):
    need_weight = bool(ctx.needs_input_grad[1])
    dx, dw = backward(dh, *ctx.saved_tensors, ctx.top_k, ctx.grad_dtype, need_weight)
    return dx, requested(dw, need_weight), *([None] * 6)


project.register_autograd(_autograd, setup_context=_context)
for op in (project, backward):
    op.register_torch_dispatch(BF16ComputeWeight, dispatch_bf16_storage)


@flop_formula(project)
def _forward_flops(x, weight, offsets, gather, *_rest, out_val=None, **kwargs):
    rows, packed = gather.numel(), weight.shape[1]
    return 2 * rows * x.shape[1] * packed + 5 * rows * (packed // 2)


@flop_formula(backward)
def _backward_flops(
    dh,
    x,
    weight,
    offsets,
    gather,
    reverse,
    top_k,
    grad_dtype,
    need_weight,
    out_val=None,
):
    return (1 + int(need_weight)) * 2 * dh.numel() * x.shape[1]
