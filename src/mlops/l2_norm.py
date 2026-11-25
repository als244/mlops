"""Model-facing L2-normalization semantic façade."""

from __future__ import annotations

import torch

from .dispatch import resolve_implementation
from .dispatch.costs import flop_formula


def l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """L2-normalize each final-dimension vector in ``x[..., D]``."""
    implementation = resolve_implementation(
        "l2_norm", x, float(eps), surface="semantic"
    )
    return implementation.apply(x, float(eps))


def _length_and_scale(x, max_norm, eps):
    length = torch.linalg.vector_norm(x.float(), dim=-1, keepdim=True)
    return length, max_norm / (length + eps)


@torch.library.custom_op("mlops::l2_clip_scale", mutates_args=())
def l2_clip_scale(x: torch.Tensor, max_norm: float, eps: float = 1e-6) -> torch.Tensor:
    """Return min(1, max_norm / (||x||₂ + eps)) in FP32 for each last-axis vector."""
    return _length_and_scale(x, max_norm, eps)[1].clamp(max=1.0)


@l2_clip_scale.register_fake
def _scale_fake(x, max_norm, eps=1e-6):
    return x.new_empty((*x.shape[:-1], 1), dtype=torch.float32)


def _scale_context(ctx, inputs, output):
    x, ctx.max_norm, ctx.eps = inputs
    ctx.save_for_backward(x)


def _scale_backward(ctx, grad):
    (x,) = ctx.saved_tensors
    length, raw = _length_and_scale(x, ctx.max_norm, ctx.eps)
    dlength = torch.where(raw <= 1, -grad * raw / (length + ctx.eps), 0)
    direction = x.float() / length.masked_fill(length == 0, 1)
    return (direction * dlength).to(x.dtype), None, None


l2_clip_scale.register_autograd(_scale_backward, setup_context=_scale_context)


@flop_formula(l2_clip_scale)
def _scale_flops(x, max_norm, eps=1e-6, *, out_val=None):
    return 2 * x.numel() + 3 * x.shape[:-1].numel()


__all__ = ["l2_clip_scale", "l2_norm"]
