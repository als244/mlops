"""Model-facing RMSNorm semantic façade."""

from __future__ import annotations

import torch

from .dispatch import resolve_implementation
from .dispatch.costs import flop_formula
from .kernels.rms_norm import can_use_fp32_row, fp32_row


def _normalized_fp32(x, eps):
    x = x.float()
    inverse_rms = (x.square().mean(-1, keepdim=True) + eps).rsqrt()
    return x * inverse_rms, inverse_rms


@torch.library.custom_op("mlops::rms_normalize_fp32", mutates_args=())
def rms_normalize_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize the last axis and retain the FP32 result for subsequent projections."""
    if can_use_fp32_row(x) and x.data_ptr() % 16 == 0:
        return fp32_row(x, None, eps, torch.float32)
    return _normalized_fp32(x, eps)[0]


@rms_normalize_fp32.register_fake
def _normalize_fake(x, eps=1e-6):
    return torch.empty_like(x, dtype=torch.float32)


def _normalize_context(ctx, inputs, output):
    x, ctx.eps = inputs
    ctx.save_for_backward(x)


def _normalize_backward(ctx, grad):
    (x,) = ctx.saved_tensors
    y, inverse_rms = _normalized_fp32(x, ctx.eps)
    dx = (grad - (grad * y).mean(-1, keepdim=True) * y) * inverse_rms
    return dx.to(x.dtype), None


rms_normalize_fp32.register_autograd(
    _normalize_backward, setup_context=_normalize_context
)


@flop_formula(rms_normalize_fp32)
def _normalize_flops(x, eps=1e-6, *, out_val=None):
    return 3 * (x.numel() + x.shape[:-1].numel())


@torch.library.custom_op("mlops::rms_gain_cast", mutates_args=())
def _gain_cast(
    x: torch.Tensor, weight: torch.Tensor, eps: float, dtype: torch.dtype
) -> torch.Tensor:
    if x.ndim < 1 or weight.shape != (x.shape[-1],) or weight.device != x.device:
        raise ValueError("expected a colocated RMS gain with one element per feature")
    if can_use_fp32_row(x) and x.data_ptr() % 16 == 0 and weight.is_contiguous():
        return fp32_row(x, weight, eps, dtype)
    return (_normalized_fp32(x, eps)[0] * weight.float()).to(dtype)


@_gain_cast.register_fake
def _gain_cast_fake(x, weight, eps, dtype):
    return x.new_empty(x.shape, dtype=dtype)


def _gain_context(ctx, inputs, output):
    x, w, ctx.eps, _ = inputs
    ctx.save_for_backward(x, w)


def _gain_backward(ctx, grad):
    x, weight = ctx.saved_tensors
    y, inv = _normalized_fp32(x, ctx.eps)
    g = grad.float()
    dx = dw = None
    if ctx.needs_input_grad[0]:
        scaled = g * weight.float()
        dx = ((scaled - (scaled * y).mean(-1, keepdim=True) * y) * inv).to(x.dtype)
    if ctx.needs_input_grad[1]:
        dw = (g * y).sum_to_size(weight.shape).to(weight.dtype)
    return dx, dw, None, None


_gain_cast.register_autograd(_gain_backward, setup_context=_gain_context)


@flop_formula(_gain_cast)
def _gain_flops(x, weight, eps, dtype, *, out_val=None):
    return 4 * x.numel() + 3 * x.shape[:-1].numel()


def rms_gain_cast(x, weight, eps, dtype):
    """Normalize and apply gain in FP32 before the final activation cast."""
    if (
        can_use_fp32_row(x)
        and weight.shape == (x.shape[-1],)
        and weight.is_contiguous()
    ):
        return _gain_cast(x, weight, eps, dtype)
    return (rms_normalize_fp32(x, eps) * weight.float()).to(dtype)


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    *,
    zero_centered: bool = False,
) -> torch.Tensor:
    """Apply the selected RMSNorm implementation.

    The normalized value is rounded to ``x``'s dtype and then scaled by
    ``weight``. A zero-centered weight (``zero_centered=True``, as Qwen 3.5
    keeps its norms) is an offset from one instead: the FP32 normalized value
    is scaled by ``1 + weight`` before the one cast, so stored weights stay
    small and the scale keeps full precision.
    """
    implementation = resolve_implementation(
        "rms_norm",
        x,
        weight,
        float(eps),
        surface="semantic",
        zero_centered=bool(zero_centered),
    )
    return implementation.apply(x, weight, float(eps), bool(zero_centered))


__all__ = ["rms_gain_cast", "rms_norm", "rms_normalize_fp32"]
