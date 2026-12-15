"""Shared hidden-side LoRA projections. Keep the token axis until the inner GEMM."""

import torch
from torch.nn import functional as F

from ..dispatch.context import weight_gradient_dtype
from ..dispatch.costs import flop_formula
from ..kernels.moe_dispatch import dispatch_backward
from ..kernels.moe_grouped_gemm import paired_mm, paired_wgrad
from ..providers.routed_rows import combine_rows, sum_rows
from .grouped import grouped_linear
from .linear import _projection_add


@torch.library.custom_op("mlops::lora_shared_gate_up", mutates_args=())
def _gate_up(
    base: torch.Tensor,
    z: torch.Tensor,
    b: torch.Tensor,
    offsets: torch.Tensor,
    order: torch.Tensor,
    slots: torch.Tensor,
    scale: float,
    grad_dtype: torch.dtype | None,
) -> torch.Tensor:
    return paired_mm(
        z, b, offsets, order=order, top_k=slots.shape[1], base=base, scale=scale
    )


@_gate_up.register_fake
def _gate_fake(base, z, b, offsets, order, slots, scale, grad_dtype):
    return torch.empty_like(base)


@torch.library.custom_op("mlops::lora_shared_gate_up_bwd", mutates_args=())
def _backward(
    grad: torch.Tensor,
    z: torch.Tensor,
    b: torch.Tensor,
    offsets: torch.Tensor,
    order: torch.Tensor,
    slots: torch.Tensor,
    scale: float,
    grad_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Scale the skinny operands, never the full activation gradient.
    dz = paired_mm(grad, b, offsets, dgrad=True, scale=scale)
    db = torch.empty_like(
        b, dtype=grad_dtype or b.dtype, memory_format=torch.contiguous_format
    )
    paired_wgrad(
        z if scale == 1 else z * scale,
        grad,
        offsets,
        db,
        order=order,
        top_k=slots.shape[1],
    )
    return dispatch_backward(dz, slots), db


@_backward.register_fake
def _backward_fake(grad, z, b, offsets, order, slots, scale, grad_dtype):
    return torch.empty_like(z), torch.empty_like(b, dtype=grad_dtype or b.dtype)


def _context(ctx, inputs, output):
    _, z, b, offsets, order, slots, ctx.scale, ctx.grad_dtype = inputs
    ctx.save_for_backward(z, b, offsets, order, slots)


def _autograd(ctx, grad):
    dz, db = _backward(grad, *ctx.saved_tensors, ctx.scale, ctx.grad_dtype)
    return grad, dz, db, None, None, None, None, None


_gate_up.register_autograd(_autograd, setup_context=_context)


@flop_formula(_gate_up)
def _forward_cost(base, z, b, *args, out_val=None):
    return base.numel() * (2 * b.shape[2] + 1)


@flop_formula(_backward)
def _backward_cost(grad, z, b, *args, out_val=None):
    return 4 * grad.numel() * b.shape[2]


def gate_up(base, tokens, a, b, offsets, order, slots, scale):
    """Adapt the base preactivation with two distinct A matrices shared by all experts."""
    z = F.linear(tokens, a[0].to(tokens.dtype))
    return _gate_up(
        base,
        z,
        b.to(tokens.dtype),
        offsets,
        order,
        slots,
        float(scale),
        weight_gradient_dtype(),
    )


def down(base, active, a, b, offsets, order, slots, scale, *, weights=None):
    """Combine expert rank vectors before applying B once per token.

    With no weights the activation already incorporates the routing score.
    """
    low = grouped_linear(active, a.to(active.dtype), offsets)
    if weights is None:
        inner = sum_rows(low, order, slots)
    else:
        inner = combine_rows(low, order, slots, weights)
    projection = b[0].to(active.dtype)
    if (
        base.is_cuda
        and base.dtype in (torch.float16, torch.bfloat16)
        and projection.shape[1] <= 32
        and torch.cuda.get_device_capability(base.device)[0] >= 8
    ):
        return _projection_add(base, inner, projection, float(scale))
    return base + scale * F.linear(inner, projection)
