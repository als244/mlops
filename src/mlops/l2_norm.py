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


def _can_clip_head_rows(x, gain):
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 4
        and x.shape[-1] == 128
        and x.is_contiguous()
        and x.numel() >= 65536
        and (
            gain is None
            or (
                gain.device == x.device
                and gain.shape == x.shape[-2:]
                and gain.is_contiguous()
            )
        )
        and torch.cuda.get_device_capability(x.device) == (12, 0)
    )


@torch.library.custom_op("mlops::clip_vector_norm", mutates_args=())
def _clip_vector_norm(
    x: torch.Tensor,
    max_norm: float,
    gain: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _can_clip_head_rows(x, gain):
        from .kernels.l2_clip import clip_head_rows

        return clip_head_rows(x, gain, max_norm, eps)
    value = x.float() if gain is None else x.float() * gain.float()
    length, raw = _length_and_scale(value, max_norm, eps)
    return (value * raw.clamp(max=1.0)).to(x.dtype), length


@_clip_vector_norm.register_fake
def _clip_fake(x, max_norm, gain, eps):
    return torch.empty_like(x), x.new_empty((*x.shape[:-1], 1), dtype=torch.float32)


def _clip_context(ctx, inputs, output):
    x, ctx.max_norm, gain, ctx.eps = inputs
    length = output[1]
    ctx.mark_non_differentiable(length)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, gain, length)


def _clip_backward(ctx, grad, _):
    x, gain, length = ctx.saved_tensors
    value = x.float() if gain is None else x.float() * gain.float()
    raw = ctx.max_norm / (length + ctx.eps)
    grad = grad.float()
    dscale = (grad * value).sum(-1, keepdim=True)
    dlength = torch.where(raw <= 1, -dscale * raw / (length + ctx.eps), 0)
    direction = value / length.masked_fill(length == 0, 1)
    dv = grad * raw.clamp(max=1.0) + direction * dlength
    dx = dw = None
    if ctx.needs_input_grad[0]:
        dx = (dv if gain is None else dv * gain.float()).to(x.dtype)
    if ctx.needs_input_grad[2]:
        dw = (dv * x.float()).sum_to_size(gain.shape).to(gain.dtype)
    return dx, None, dw, None


_clip_vector_norm.register_autograd(_clip_backward, setup_context=_clip_context)


@flop_formula(_clip_vector_norm)
def _clip_flops(x, max_norm, gain, eps, *, out_val=None):
    return (3 + int(gain is not None)) * x.numel() + 4 * x.shape[:-1].numel()


def clip_vector_norm(x, max_norm, gain=None, eps=1e-6):
    """Apply optional feature gains and clip each last-axis vector in FP32 before casting."""
    if _can_clip_head_rows(x, gain):
        return _clip_vector_norm(x, max_norm, gain, eps)[0]
    value = x.float() if gain is None else x.float() * gain.float()
    return (value * l2_clip_scale(value, max_norm, eps)).to(x.dtype)


__all__ = ["clip_vector_norm", "l2_clip_scale", "l2_norm"]
