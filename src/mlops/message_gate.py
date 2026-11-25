"""Normalized cross-pass gates with compact activations for training."""

import torch
from torch.nn import functional as F

from .dispatch.costs import flop_formula
from .rms_norm import _normalized_fp32, rms_gain_cast


@torch.library.custom_op("mlops::message_gate_backward_projections", mutates_args=())
def _backward_projections(
    grad: torch.Tensor,
    low: torch.Tensor,
    forget_weight: torch.Tensor,
    gain_weight: torch.Tensor,
    norm_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Coupling the projection replay to the incoming RMS cotangent keeps the two
    # wide GEMMs at their backward use, including within a combined recompute task.
    if grad.dtype == torch.float64:
        grad = grad.float()
    return (
        F.linear(low, forget_weight),
        F.linear(low, gain_weight),
        (grad * norm_weight.float()).contiguous(),
    )


@_backward_projections.register_fake
def _fake(grad, low, forget_weight, gain_weight, norm_weight):
    return (
        low.new_empty((*low.shape[:-1], forget_weight.shape[0])),
        low.new_empty((*low.shape[:-1], gain_weight.shape[0])),
        grad.new_empty(grad.shape, dtype=torch.float32),
    )


@flop_formula(_backward_projections)
def _work(grad, low, forget_weight, gain_weight, norm_weight, *, out_val=None):
    return (
        2 * low.numel() * (forget_weight.shape[0] + gain_weight.shape[0]) + grad.numel()
    )


@torch.library.custom_op("mlops::normalized_message_gate", mutates_args=())
def _gate(
    state: torch.Tensor,
    message: torch.Tensor,
    low: torch.Tensor,
    forget_weight: torch.Tensor,
    gain_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    dtype: torch.dtype,
) -> torch.Tensor:
    if (
        state.shape != message.shape
        or state.shape[:-1] != low.shape[:-1]
        or (
            forget_weight.shape != (state.shape[-1], low.shape[-1])
            or gain_weight.shape != forget_weight.shape
            or norm_weight.shape != (state.shape[-1],)
        )
    ):
        raise ValueError("incompatible state, message or projection geometry")
    forget = F.linear(low, forget_weight)
    gain = F.linear(low, gain_weight)
    if state.is_cuda:
        from .kernels.message_gate import message_gate_mix

        mix = message_gate_mix(state, message, forget, gain)
    else:
        mix = (1 - forget.tanh()) * state.float() + gain.tanh() * message.float()
    return rms_gain_cast(mix, norm_weight, eps, dtype)


@_gate.register_fake
def _gate_fake(
    state, message, low, forget_weight, gain_weight, norm_weight, eps, dtype
):
    return state.new_empty(state.shape, dtype=dtype)


@flop_formula(_gate)
def _gate_work(
    state,
    message,
    low,
    forget_weight,
    gain_weight,
    norm_weight,
    eps,
    dtype,
    *,
    out_val=None,
):
    # Two GEMMs, two tanh, four blend operations and the existing RMS-with-gain formula.
    n = state.numel()
    return (
        2 * low.numel() * (forget_weight.shape[0] + gain_weight.shape[0])
        + 10 * n
        + 3 * state.shape[:-1].numel()
    )


class _NormalizedMessageGate(torch.autograd.Function):
    @staticmethod
    def forward(
        state, message, low, forget_weight, gain_weight, norm_weight, eps, dtype
    ):
        return torch.ops.mlops.normalized_message_gate.default(
            state, message, low, forget_weight, gain_weight, norm_weight, eps, dtype
        )

    @staticmethod
    def setup_context(ctx, inputs, output):
        *tensors, ctx.eps, _ = inputs
        ctx.save_for_backward(*tensors)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        state, message, low, fw, gw, norm = ctx.saved_tensors
        ds, dm, dl, df, dg, dn, _, _ = ctx.needs_input_grad
        forget, gain, scaled = _backward_projections(grad, low, fw, gw, norm)
        forget, gain = forget.tanh(), gain.tanh()
        keep = 1 - forget
        mix = keep * state.float() + gain * message.float()
        y, inv = _normalized_fp32(mix, ctx.eps)
        dmix = (scaled - (scaled * y).mean(-1, keepdim=True) * y) * inv
        dx = (dmix * keep).to(state.dtype) if ds else None
        dmsg = (dmix * gain).to(message.dtype) if dm else None
        dnorm = (
            (grad.float() * y).sum_to_size(norm.shape).to(norm.dtype) if dn else None
        )
        dforget = (
            torch.ops.aten.tanh_backward(-(dmix * state.float()), forget)
            if dl or df
            else None
        )
        dgain = (
            torch.ops.aten.tanh_backward(dmix * message.float(), gain)
            if dl or dg
            else None
        )
        dlow = dgain @ gw + dforget @ fw if dl else None
        flat = low.reshape(-1, low.shape[-1])
        dfw = dforget.reshape(-1, fw.shape[0]).T @ flat if df else None
        dgw = dgain.reshape(-1, gw.shape[0]).T @ flat if dg else None
        return dx, dmsg, dlow, dfw, dgw, dnorm, None, None


_gate.register_autograd(
    _NormalizedMessageGate.backward, setup_context=_NormalizedMessageGate.setup_context
)


def normalized_message_gate(
    state, message, low, forget_weight, gain_weight, norm_weight, eps, dtype
):
    """Mix a state and cross-pass message, then apply the following learned RMS gain."""
    return _NormalizedMessageGate.apply(
        state,
        message,
        low.float(),
        forget_weight.float(),
        gain_weight.float(),
        norm_weight,
        eps,
        dtype,
    )
