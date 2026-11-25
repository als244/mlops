"""Packed residual convolutions and FP32 gates shared by eager and compiled Inkling."""

import math

import torch
from torch.nn import functional as F

from .dispatch.costs import flop_formula


def _shift(x, lag, positions):
    length = x.shape[1]
    if not lag:
        return torch.where((positions >= 0).unsqueeze(-1), x, 0.0)
    value = F.pad(x, (0, 0, lag, 0))[:, :length]
    return torch.where((positions >= lag).unsqueeze(-1), value, 0.0)


def _static_taps(x, weight, positions):
    value = x.float()
    taps = weight.shape[-1]
    acc = torch.zeros_like(value)
    for tap in range(taps):
        v = _shift(value, taps - tap - 1, positions)
        acc = torch.addcmul(acc, v, weight[:, 0, tap].float())
    return ((acc + value) / math.sqrt(taps + 1)).to(x.dtype).contiguous()


@torch.library.custom_op("mlops::packed_residual_conv", mutates_args=())
def packed_residual_conv(
    x: torch.Tensor, weight: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """Static depthwise taps in oldest-to-newest order; reset at packed boundaries."""
    if x.is_cuda and 0 < weight.shape[-1] <= 8:
        from .kernels.inkling_activation import residual_conv

        return residual_conv(
            x, weight, positions, 1 / math.sqrt(weight.shape[-1] + 1), backward=False
        )
    return _static_taps(x, weight, positions)


@packed_residual_conv.register_fake
def _conv_fake(x, weight, positions):
    return x.new_empty(x.shape)


@torch.library.custom_op("mlops::packed_residual_conv_dx", mutates_args=())
def _conv_dx(
    grad: torch.Tensor, weight: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    taps = weight.shape[-1]
    if grad.is_cuda and 0 < taps <= 8:
        from .kernels.inkling_activation import residual_conv

        return residual_conv(
            grad, weight, positions, 1 / math.sqrt(taps + 1), backward=True
        )
    g = grad.float() / math.sqrt(taps + 1)
    acc = torch.zeros_like(g)
    for lag in range(taps):
        term = torch.where(
            (positions >= lag).unsqueeze(-1),
            g * weight[:, 0, taps - 1 - lag].float(),
            0.0,
        )
        acc = acc + F.pad(term, (0, 0, 0, lag))[:, lag : lag + g.shape[1]]
    return (acc + g).to(grad.dtype).contiguous()


@_conv_dx.register_fake
def _dx_fake(grad, weight, positions):
    return grad.new_empty(grad.shape)


def _conv_context(ctx, inputs, output):
    x, weight, positions = inputs
    ctx.save_for_backward(x if ctx.needs_input_grad[1] else None, weight, positions)


def _conv_backward(ctx, grad):
    x, weight, positions = ctx.saved_tensors
    dx = _conv_dx(grad, weight, positions) if ctx.needs_input_grad[0] else None
    dw = None
    if ctx.needs_input_grad[1]:
        taps = weight.shape[-1]
        g = grad.float() / math.sqrt(taps + 1)
        windows = torch.stack(
            [_shift(x.float(), taps - 1 - k, positions) for k in range(taps)], dim=-1
        )
        dw = (g.unsqueeze(-1) * windows).sum((0, 1)).unsqueeze(1).to(weight.dtype)
    return dx, dw, None


packed_residual_conv.register_autograd(_conv_backward, setup_context=_conv_context)


class PackedResidualConv(torch.autograd.Function):
    """Expose the explicit VJP to functional gradient transforms as well."""

    @staticmethod
    def forward(x, weight, positions):
        return torch.ops.mlops.packed_residual_conv.default(x, weight, positions)

    setup_context = staticmethod(_conv_context)
    backward = staticmethod(_conv_backward)


@flop_formula(packed_residual_conv, _conv_dx)
def _conv_cost(x, weight, positions, out_val=None):
    return (2 * weight.shape[-1] + 2) * x.numel()


@torch.library.custom_op("mlops::residual_tap_mix", mutates_args=())
def residual_tap_mix(
    windows: torch.Tensor,
    weights: torch.Tensor,
    residual: torch.Tensor,
    divisor: float,
    ordered: bool,
) -> torch.Tensor:
    if ordered:
        value = torch.zeros_like(residual)
        for tap in range(windows.shape[-1]):
            value = torch.addcmul(value, windows[..., tap], weights[..., tap])
    else:
        value = (windows * weights).sum(-1).reshape_as(residual)
    return (value + residual) / divisor


@residual_tap_mix.register_fake
def _tap_fake(windows, weights, residual, divisor, ordered):
    return residual.new_empty(residual.shape)


def _tap_context(ctx, inputs, output):
    windows, weights, _, ctx.divisor, _ = inputs
    ctx.save_for_backward(windows, weights)


def _tap_backward(ctx, grad):
    windows, weights = ctx.saved_tensors
    g = grad / ctx.divisor
    rows = g.reshape(windows.shape[:-1]).unsqueeze(-1)
    return (
        rows * weights,
        (rows * windows).sum_to_size(weights.shape)
        if ctx.needs_input_grad[1]
        else None,
        g,
        None,
        None,
    )


residual_tap_mix.register_autograd(_tap_backward, setup_context=_tap_context)


class ResidualTapMix(torch.autograd.Function):
    """Expose the same tap derivative to functional gradient transforms."""

    @staticmethod
    def forward(windows, weights, residual, divisor, ordered):
        return torch.ops.mlops.residual_tap_mix.default(
            windows, weights, residual, divisor, ordered
        )

    setup_context = staticmethod(_tap_context)
    backward = staticmethod(_tap_backward)


@flop_formula(residual_tap_mix)
def _tap_cost(windows, weights, residual, divisor, ordered, out_val=None):
    return windows.numel() * 2 + residual.numel() * 2


@torch.library.custom_op("mlops::routed_softcapped_swiglu", mutates_args=())
def routed_softcapped_swiglu(
    gu: torch.Tensor, gamma: torch.Tensor, gate_cap: float, up_cap: float
) -> torch.Tensor:
    if (
        gu.is_cuda
        and gamma.device == gu.device
        and gu.is_contiguous()
        and gamma.is_contiguous()
        and gu.shape[-1] % 2 == 0
        and gamma.shape == (*gu.shape[:-1], 1)
        and gate_cap > 0
        and up_cap > 0
        and gu.dtype in (torch.bfloat16, torch.float32, torch.float16)
        and gamma.dtype in (torch.bfloat16, torch.float32, torch.float16)
    ):
        from .kernels.inkling_activation import routed_activation

        return routed_activation(gu, gamma, gate_cap, up_cap)
    gate, up = gu.float().unflatten(-1, (-1, 2)).unbind(-1)
    return (
        (gate / gate_cap).tanh()
        * gate_cap
        * gate.sigmoid()
        * ((up / up_cap).tanh() * up_cap)
        * gamma
    ).to(gu.dtype)


@routed_softcapped_swiglu.register_fake
def _gate_fake(gu, gamma, gate_cap, up_cap):
    pairs = (*gu.shape[:-1], gu.shape[-1] // 2)
    return gu.new_empty(torch.broadcast_shapes(pairs, gamma.shape))


def _gate_context(ctx, inputs, output):
    gu, gamma, ctx.gc, ctx.uc = inputs
    ctx.save_for_backward(gu, gamma)


@torch.library.custom_op("mlops::routed_softcapped_swiglu_backward", mutates_args=())
def _gate_derivative(
    grad: torch.Tensor, gu: torch.Tensor, gamma: torch.Tensor, gc: float, uc: float
) -> tuple[torch.Tensor, torch.Tensor]:
    from .kernels.inkling_activation import routed_activation_backward

    return routed_activation_backward(grad, gu, gamma, gc, uc)


def _gate_reference_gradients(grad, gu, gamma, gc, uc):
    gate, up = gu.float().unflatten(-1, (-1, 2)).unbind(-1)
    g, u, s = (gate / gc).tanh(), (up / uc).tanh(), gate.sigmoid()
    ag, au = g * gc, u * uc
    dp = grad.float() * gamma
    dg = torch.ops.aten.tanh_backward(
        (dp * au * s) * gc, g
    ) / gc + torch.ops.aten.sigmoid_backward(dp * au * ag, s)
    du = torch.ops.aten.tanh_backward((dp * (ag * s)) * uc, u) / uc
    dw = (grad.float() * (ag * s * au)).sum_to_size(gamma.shape)
    return torch.stack((dg, du), -1).flatten(-2).to(gu.dtype), dw.to(gamma.dtype)


@_gate_derivative.register_fake
def _gate_derivative_fake(grad, gu, gamma, gc, uc):
    return gu.new_empty(gu.shape), gamma.new_empty(gamma.shape)


@flop_formula(_gate_derivative)
def _gate_derivative_cost(grad, gu, gamma, gc, uc, out_val=None):
    # Rebuild both softcaps, sigmoid and the gated value (11 ops), then
    # differentiate the three products and two softcaps (15 ops). The routing
    # weight gradient sums the resulting per-feature contributions by row.
    return 26 * grad.numel() + grad.numel() - gamma.numel()


def _gate_backward(ctx, grad):
    gu, gamma = ctx.saved_tensors
    gc, uc = ctx.gc, ctx.uc
    fast = (
        gu.is_cuda
        and grad.is_contiguous()
        and gu.is_contiguous()
        and gamma.is_contiguous()
        and gamma.shape == (*grad.shape[:-1], 1)
        and gu.shape == (*grad.shape[:-1], 2 * grad.shape[-1])
        and 0 < grad.shape[-1] <= 4096
        and gc > 0
        and uc > 0
        and gu.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and gamma.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )
    derivative = _gate_derivative if fast else _gate_reference_gradients
    return *derivative(grad, gu, gamma, gc, uc), None, None


routed_softcapped_swiglu.register_autograd(_gate_backward, setup_context=_gate_context)


@flop_formula(routed_softcapped_swiglu)
def _gate_cost(gu, gamma, gate_cap, up_cap, out_val=None):
    # Each pair has two three-op softcaps, a four-op sigmoid and two products.
    # Only the multiplication by the routing weight needs the broadcast shape.
    return 12 * (gu.numel() // 2) + out_val.numel()


@torch.library.custom_op("mlops::sigmoid_gated_value", mutates_args=())
def sigmoid_gated_value(value: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if (
        value.is_cuda
        and gate.device == value.device
        and value.is_contiguous()
        and gate.is_contiguous()
        and value.shape == gate.shape
    ):
        from .kernels.inkling_activation import gated_value

        return gated_value(value, gate)
    return (value.float() * gate.float().sigmoid()).to(value.dtype)


@sigmoid_gated_value.register_fake
def _gate_value_fake(value, gate):
    if value.shape == gate.shape:
        return torch.empty_like(value)
    return value.new_empty(torch.broadcast_shapes(value.shape, gate.shape))


def _value_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _value_backward(ctx, grad):
    value, gate = ctx.saved_tensors
    s = gate.float().sigmoid()
    return (grad.float() * s).to(value.dtype), torch.ops.aten.sigmoid_backward(
        grad.float() * value.float(), s
    ).to(gate.dtype)


sigmoid_gated_value.register_autograd(_value_backward, setup_context=_value_context)


@flop_formula(sigmoid_gated_value)
def _value_cost(value, gate, out_val=None):
    return 4 * gate.numel() + out_val.numel()
