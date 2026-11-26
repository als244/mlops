"""Packed residual convolution with a per-token, per-head dynamic tap projection."""

import math

import torch
from torch.nn import functional as F

from ...dispatch.costs import flop_formula
from .inkling_activation import _shift


def _validate(x, static, coeff, positions):
    if x.ndim != 3 or coeff.ndim != 4 or positions.ndim != 2:
        raise ValueError(
            "expected [batch, time, channels], [batch, time, heads, taps] and packed positions"
        )
    batch, time, heads, taps = coeff.shape
    if (
        x.shape[:2] != (batch, time)
        or heads < 1
        or taps < 1
        or x.shape[-1] < 1
        or x.shape[-1] % heads
        or static.shape != (taps, x.shape[-1])
        or positions.shape not in ((1, time), (batch, time))
    ):
        raise ValueError("incompatible dynamic convolution shapes")
    if any(arg.device != x.device for arg in (static, coeff, positions)):
        raise ValueError("expected colocated convolution inputs")


def _direct(x, coeff):
    return x.is_cuda and coeff.shape[-1] == 4 and x.shape[-1] // coeff.shape[-2] <= 512


def _weight(static, coeff, lag):
    return (
        static[lag].float().unflatten(0, (coeff.shape[-2], -1))
        + coeff[..., lag, None].float()
    )


@torch.library.custom_op("mlops::dynamic_residual_conv", mutates_args=())
def dynamic_residual_conv(
    x: torch.Tensor,
    static: torch.Tensor,
    coeff: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Apply the residual plus packed causal taps, with tap zero at the current row."""
    _validate(x, static, coeff, positions)
    if _direct(x, coeff):
        from ...kernels.dynamic_residual_conv import dynamic_conv

        return dynamic_conv(x, static, coeff, positions)[0]
    heads, taps = coeff.shape[-2:]
    terms = [
        _shift(x.float(), lag, positions).unflatten(-1, (heads, -1))
        * _weight(static, coeff, lag)
        for lag in range(taps)
    ]
    total = torch.stack(terms, -1).sum(-1).reshape_as(x)
    return ((total + x.float()) / math.sqrt(2 * taps + 1)).to(x.dtype).contiguous()


@dynamic_residual_conv.register_fake
def _fake(x, static, coeff, positions):
    return x.new_empty(x.shape)


@torch.library.custom_op(
    "mlops::dynamic_residual_conv_backward",
    mutates_args=(),
    schema="(Tensor grad, Tensor x, Tensor static, Tensor coeff, Tensor positions, bool dx, bool dc) -> (Tensor?, Tensor?)",
)
def _backward_op(
    grad: torch.Tensor,
    x: torch.Tensor,
    static: torch.Tensor,
    coeff: torch.Tensor,
    positions: torch.Tensor,
    dx: bool,
    dc: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not dx and not dc:
        return None, None
    if _direct(x, coeff):
        from ...kernels.dynamic_residual_conv import dynamic_conv

        return dynamic_conv(x, static, coeff, positions, grad, dx=dx, dc=dc)
    heads, taps = coeff.shape[-2:]
    g = grad.float() / math.sqrt(2 * taps + 1)
    acc = torch.zeros_like(g) if dx else None
    dcoeff = coeff.new_empty(coeff.shape) if dc else None
    for lag in range(taps):
        if dc:
            dcoeff[..., lag] = (
                (_shift(x.float(), lag, positions) * g)
                .unflatten(-1, (heads, -1))
                .sum(-1)
            )
        if dx:
            term = g * _weight(static, coeff, lag).flatten(-2)
            valid = torch.where((positions >= lag).unsqueeze(-1), term, 0.0)
            acc = acc + F.pad(valid, (0, 0, 0, lag))[:, lag : lag + x.shape[1]]
    return (acc + g).to(x.dtype).contiguous() if dx else None, dcoeff


@_backward_op.register_fake
def _fake_backward(grad, x, static, coeff, positions, dx, dc):
    gx = x.new_empty(x.shape) if dx else None
    gc = coeff.new_empty(coeff.shape) if dc else None
    return gx, gc


def _context(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


@torch.autograd.function.once_differentiable
def _backward(ctx, grad):
    x, static, coeff, positions = ctx.saved_tensors
    dx, ds, dc, _ = ctx.needs_input_grad
    gx, gc = _backward_op(grad, x, static, coeff, positions, dx, dc)
    gs = None
    if ds:
        # Static tap gradients reduce across tokens. They are absent for frozen LoRA bases.
        taps = static.shape[0]
        g = grad.float() / math.sqrt(2 * taps + 1)
        gs = torch.stack(
            [(_shift(x.float(), lag, positions) * g).sum((0, 1)) for lag in range(taps)]
        ).to(static.dtype)
    return gx, gs, gc, None


dynamic_residual_conv.register_autograd(_backward, setup_context=_context)


class DynamicResidualConv(torch.autograd.Function):
    """Expose the explicit derivative to torch.func as well as ordinary autograd."""

    @staticmethod
    def forward(x, static, coeff, positions):
        return torch.ops.mlops.dynamic_residual_conv.default(
            x, static, coeff, positions
        )

    setup_context = staticmethod(_context)
    backward = staticmethod(_backward)


@flop_formula(dynamic_residual_conv)
def _cost(x, static, coeff, positions, out_val=None):
    return x.numel() * (3 * static.shape[0] + 1)


@flop_formula(_backward_op)
def _backward_cost(grad, x, static, coeff, positions, dx, dc, out_val=None):
    taps = static.shape[0]
    # Scale the incoming gradient once, then gather dX and/or reduce channels for dCoeff.
    return (
        x.numel() * (int(dx or dc) + int(dx) * (3 * taps) + int(dc) * 2 * taps)
        - int(dc) * coeff.numel()
    )
