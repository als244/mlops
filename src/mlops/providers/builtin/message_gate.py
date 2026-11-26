"""Normalized cross-pass gate with a compact backward context."""

import torch
from torch.nn import functional as F

from ...dispatch.costs import flop_formula
from .rms_transforms import rms_gain_cast


@torch.library.custom_op(
    "mlops::message_gate_backward_rows",
    mutates_args=(),
    schema="(Tensor grad, Tensor state, Tensor message, Tensor low, Tensor forget_weight, Tensor gain_weight, Tensor norm_weight, float eps, bool norm_grad) -> (Tensor, Tensor, Tensor, Tensor, Tensor?)",
)
def _backward_rows(
    grad: torch.Tensor,
    state: torch.Tensor,
    message: torch.Tensor,
    low: torch.Tensor,
    forget_weight: torch.Tensor,
    gain_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    norm_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    # The two FP32 GEMMs run only when the normalized gate's cotangent is available.
    forget = F.linear(low, forget_weight)
    gain = F.linear(low, gain_weight)
    if state.is_cuda and 0 < state.shape[-1] <= 8192:
        from ...kernels.message_gate import backward_rows

        return backward_rows(
            grad, state, message, forget, gain, norm_weight, eps, norm_grad
        )
    forget, gain = forget.tanh(), gain.tanh()
    mix = (1 - forget) * state.float() + gain * message.float()
    inv = (mix.square().mean(-1, keepdim=True) + eps).rsqrt()
    y = mix * inv
    scaled = grad.float() * norm_weight.float()
    dmix = (scaled - (scaled * y).mean(-1, keepdim=True) * y) * inv
    return (
        (dmix * (1 - forget)).to(state.dtype),
        (dmix * gain).to(message.dtype),
        torch.ops.aten.tanh_backward(-(dmix * state.float()), forget),
        torch.ops.aten.tanh_backward(dmix * message.float(), gain),
        (grad.float() * y).sum_to_size(norm_weight.shape).to(norm_weight.dtype)
        if norm_grad
        else None,
    )


@_backward_rows.register_fake
def _fake(
    grad, state, message, low, forget_weight, gain_weight, norm_weight, eps, norm_grad
):
    return (
        state.new_empty(state.shape),
        message.new_empty(message.shape),
        low.new_empty(state.shape),
        low.new_empty(message.shape),
        norm_weight.new_empty(norm_weight.shape) if norm_grad else None,
    )


@flop_formula(_backward_rows)
def _work(
    grad,
    state,
    message,
    low,
    forget_weight,
    gain_weight,
    norm_weight,
    eps,
    norm_grad,
    *,
    out_val=None,
):
    n, width = state.numel(), state.shape[-1]
    rows = n // width
    # Two expanded GEMMs, two tanh, blend, RMS and its VJP, and four gate derivatives.
    return (
        4 * n * low.shape[-1]
        + 26 * n
        + 2 * rows
        + int(norm_grad) * max(0, 2 * n - width)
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
        from ...kernels.message_gate import message_gate_mix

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
        xs, ms, forget, gain, dnorm = _backward_rows(
            grad, state, message, low, fw, gw, norm, ctx.eps, dn
        )
        dlow = gain @ gw + forget @ fw if dl else None
        flat = low.reshape(-1, low.shape[-1])
        dfw = forget.reshape(-1, fw.shape[0]).T @ flat if df else None
        dgw = gain.reshape(-1, gw.shape[0]).T @ flat if dg else None
        return xs if ds else None, ms if dm else None, dlow, dfw, dgw, dnorm, None, None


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
