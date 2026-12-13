"""Fused last-axis RMSNorm with a distinct feature gain for each group."""

import torch

from ...dispatch.context import weight_gradient_dtype
from ...dispatch.costs import flop_formula
from ..native_torch.rms_norm import apply as torch_rms_norm


@torch.library.custom_op("mlops::grouped_rms_norm_fwd", mutates_args=())
def _forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    zero_centered: bool,
    grad_dtype: torch.dtype | None,
    fuse_input_gradient: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    return out, _normalize(out, x, weight, eps, zero_centered)


def _normalize(out, x, weight, eps, zero_centered):
    import triton

    from ...kernels.short_rms_norm import fwd_rms_norm_head

    groups, width = weight.shape
    rows = x.numel() // weight.numel()
    tile = max(1, min(32, 8192 // triton.next_power_of_2(width)))
    rstd = x.new_empty(x.shape[:-1], dtype=torch.float32)
    if rows:
        fwd_rms_norm_head[(triton.cdiv(rows, tile), groups)](
            x.contiguous(),
            weight.contiguous(),
            out,
            rstd,
            rows,
            eps,
            width,
            zero_centered,
            tile,
            groups,
            num_warps=4,
        )
    return rstd


@_forward.register_fake
def _fake_forward(x, weight, eps, zero_centered, grad_dtype, fuse_input_gradient=False):
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        x.new_empty(x.shape[:-1], dtype=torch.float32),
    )


@torch.library.custom_op("mlops::grouped_rms_norm_bwd", mutates_args=())
def _backward(
    grad: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    zero_centered: bool,
    grad_dtype: torch.dtype | None,
    need_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    import triton

    from ...kernels.short_rms_norm import bwd_rms_norm_head

    groups, width = weight.shape
    rows = x.numel() // weight.numel()
    tile = max(1, min(32, 16384 // triton.next_power_of_2(width)))
    programs = triton.cdiv(rows, tile)
    dx = torch.empty_like(x, memory_format=torch.contiguous_format)
    partials = (
        x.new_empty((programs, groups, width), dtype=torch.float32)
        if need_weight
        else None
    )
    if rows:
        bwd_rms_norm_head[(programs, groups)](
            grad.contiguous(),
            x.contiguous(),
            weight.contiguous(),
            rstd.contiguous(),
            dx,
            partials,
            rows,
            width,
            zero_centered,
            tile,
            groups,
            num_warps=4,
        )
    dtype = grad_dtype or weight.dtype
    dw = partials.sum(0).to(dtype) if need_weight else weight.new_empty(0, dtype=dtype)
    return dx, dw


@_backward.register_fake
def _fake_backward(grad, x, weight, rstd, zero_centered, grad_dtype, need_weight):
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        weight.new_empty(
            weight.shape if need_weight else (0,), dtype=grad_dtype or weight.dtype
        ),
    )


def _setup(ctx, inputs, output):
    x, weight, _, ctx.zero_centered, ctx.grad_dtype, ctx.fuse_input_gradient = inputs
    ctx.save_for_backward(x, weight, output[1])
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(output[1])


def _vjp(ctx, grad, _):
    need_weight = ctx.needs_input_grad[1]
    if ctx.fuse_input_gradient and ctx.zero_centered and not need_weight:
        # Expose one row reduction to the compiler so surrounding branch and
        # residual gradients can share its loads and final store.
        x, weight, rstd = ctx.saved_tensors
        reciprocal = rstd.unsqueeze(-1)
        normalized = x.float() * reciprocal
        scaled = grad.float() * (1.0 + weight.float())
        correction = (scaled * normalized).mean(-1, keepdim=True)
        dx = (reciprocal * (scaled - normalized * correction)).to(x.dtype)
        return dx, None, None, None, None, None
    dx, dw = _backward(
        grad, *ctx.saved_tensors, ctx.zero_centered, ctx.grad_dtype, need_weight
    )
    return dx, dw if need_weight else None, None, None, None, None


_forward.register_autograd(_vjp, setup_context=_setup)


@flop_formula(_forward)
def _forward_flops(x, weight, *_args, out_val=None, **_kwargs):
    return 5 * x.numel() + 3 * (x.numel() // weight.shape[-1])


@flop_formula(_backward)
def _backward_flops(grad, x, weight, *_args, out_val=None, **_kwargs):
    return 10 * x.numel() + x.numel() // weight.shape[-1]


def grouped_rms_norm(x, weight, eps=1e-5, *, zero_centered=False):
    """Normalize the last dimension of [..., groups, width] with a [groups, width] gain."""
    if weight.ndim != 2 or x.shape[-2:] != weight.shape or not all(weight.shape):
        raise ValueError(
            "grouped RMSNorm requires matching nonempty group and feature dimensions"
        )
    if (
        not x.is_floating_point()
        or not weight.is_floating_point()
        or x.device != weight.device
    ):
        raise ValueError(
            "grouped RMSNorm requires floating-point inputs on the same device"
        )
    if (
        x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and x.shape[-1] <= 16384
    ):
        return _forward(
            x,
            weight,
            float(eps),
            bool(zero_centered),
            weight_gradient_dtype(),
            torch.compiler.is_compiling(),
        )[0]
    return torch_rms_norm(x, weight, eps, zero_centered)


@torch.library.custom_op("mlops::grouped_rms_norm_fwd_into", mutates_args=("out",))
def _forward_into(
    out: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    zero_centered: bool,
    grad_dtype: torch.dtype | None,
    fuse_input_gradient: bool = False,
) -> torch.Tensor:
    from ...kernels.destinations import check_output

    check_output(out, x, weight)
    return _normalize(out, x, weight, eps, zero_centered)


@_forward_into.register_fake
def _fake_into(
    out, x, weight, eps, zero_centered, grad_dtype, fuse_input_gradient=False
):
    return x.new_empty(x.shape[:-1], dtype=torch.float32)


@flop_formula(_forward_into)
def _into_flops(out, *args, **kwargs):
    return _forward_flops(*args, **kwargs)
