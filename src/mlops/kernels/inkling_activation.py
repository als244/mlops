"""Packed depthwise residual convolution and pointwise Inkling gates."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _packed_residual_conv(
    X,
    Weight,
    Position,
    Out,
    T: tl.constexpr,
    C: tl.constexpr,
    XB: tl.constexpr,
    XT: tl.constexpr,
    XC: tl.constexpr,
    WC: tl.constexpr,
    WK: tl.constexpr,
    PB: tl.constexpr,
    PT: tl.constexpr,
    TAPS: tl.constexpr,
    INVERSE: tl.constexpr,
    BACKWARD: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    b = tl.program_id(2)
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    valid = (t[:, None] < T) & (c[None, :] < C)
    src = X + b * XB + t[:, None] * XT + c[None, :] * XC
    pos = Position + b * PB + t * PT
    center = tl.load(src, valid, other=0).to(tl.float32)
    acc = tl.full((BT, BC), 0, tl.float32)
    for k in tl.static_range(TAPS):
        if BACKWARD:
            # Autograd visits the last tap's slice first. Accumulate the
            # future cotangents locally, then add the direct residual path.
            lag = k
            inside = t + lag < T
            p = tl.load(pos + lag * PT, inside, other=-1)
            v = tl.load(src + lag * XT, valid & inside[:, None], other=0).to(tl.float32)
            w = tl.load(Weight + c * WC + (TAPS - 1 - k) * WK, c < C, other=0)
            acc += tl.where((p >= lag)[:, None], (v * INVERSE) * w.to(tl.float32), 0.0)
        else:
            lag = TAPS - 1 - k
            p = tl.load(pos, t < T, other=-1)
            inside = (t >= lag) & (p >= lag)
            v = tl.load(src - lag * XT, valid & inside[:, None], other=0).to(tl.float32)
            w = tl.load(Weight + c * WC + k * WK, c < C, other=0)
            acc = tl.fma(v, w.to(tl.float32)[None, :], acc)
    if BACKWARD:
        out = acc + center * INVERSE
    else:
        out = (acc + center) * INVERSE
    tl.store(Out + (b * T + t[:, None]) * C + c[None, :], out, valid)


def residual_conv(x, weight, positions, inverse, *, backward):
    batch, length, width = x.shape
    if (
        weight.shape[:2] != (width, 1)
        or positions.ndim != 2
        or positions.shape[0] not in (1, batch)
        or positions.shape[1] != length
        or weight.device != x.device
        or positions.device != x.device
    ):
        raise ValueError(
            "expected colocated [B,T,C] values, [C,1,K] taps and [B,T] positions"
        )
    out = x.new_empty(x.shape)
    if x.numel():
        bt, bc = 8, 128
        _packed_residual_conv[(triton.cdiv(length, bt), triton.cdiv(width, bc), batch)](
            x,
            weight,
            positions,
            out,
            length,
            width,
            *x.stride(),
            weight.stride(0),
            weight.stride(2),
            0 if positions.shape[0] == 1 else positions.stride(0),
            positions.stride(1),
            weight.shape[-1],
            inverse,
            backward,
            bt,
            bc,
            enable_fp_fusion=False,
        )
    return out


@triton.jit
def _routed_softcapped_swiglu(
    GU,
    Gamma,
    Out,
    N,
    D: tl.constexpr,
    GC: tl.constexpr,
    UC: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
):
    block = tl.program_id(0)
    if WIDE_INDEX:
        block = block.to(tl.int64)
    i = block * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(GU + 2 * i, i < N, other=0).to(tl.float32)
    up = tl.load(GU + 2 * i + 1, i < N, other=0).to(tl.float32)
    gamma = tl.load(Gamma + i // D, i < N, other=0).to(tl.float32)
    s = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-gate))
    g = libdevice.tanh(gate * (1.0 / GC)) * GC
    u = libdevice.tanh(up * (1.0 / UC)) * UC
    tl.store(Out + i, ((g * s) * u) * gamma, i < N)


def routed_activation(gu, gamma, gc, uc):
    width = gu.shape[-1] // 2
    out = gu.new_empty((*gu.shape[:-1], width))
    if out.numel():
        _routed_softcapped_swiglu[(triton.cdiv(out.numel(), 512),)](
            gu,
            gamma,
            out,
            out.numel(),
            width,
            gc,
            uc,
            512,
            gu.numel() > 2**31,
            enable_fp_fusion=False,
        )
    return out


@triton.jit
def _routed_softcapped_swiglu_bwd(
    Grad,
    GU,
    Gamma,
    DGU,
    DGamma,
    D: tl.constexpr,
    GC: tl.constexpr,
    UC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, BLOCK)
    base = 2 * (row * D + i)
    gate = tl.load(GU + base, i < D, other=0).to(tl.float32)
    up = tl.load(GU + base + 1, i < D, other=0).to(tl.float32)
    grad = tl.load(Grad + row * D + i, i < D, other=0).to(tl.float32)
    scale = tl.load(Gamma + row).to(tl.float32)
    g = libdevice.tanh(gate * (1.0 / GC))
    u = libdevice.tanh(up * (1.0 / UC))
    sig = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-gate))
    ag, au = g * GC, u * UC
    dp = grad * scale
    dg = ((dp * au * sig) * GC) * (1.0 - g * g) / GC + (dp * au * ag) * (
        1.0 - sig
    ) * sig
    du = ((dp * (ag * sig)) * UC) * (1.0 - u * u) / UC
    tl.store(DGU + base, dg, i < D)
    tl.store(DGU + base + 1, du, i < D)
    tl.store(DGamma + row, tl.sum(grad * ((ag * sig) * au), 0))


def routed_activation_backward(grad, gu, gamma, gc, uc):
    width = grad.shape[-1]
    dgu, dgamma = torch.empty_like(gu), torch.empty_like(gamma)
    if grad.numel():
        _routed_softcapped_swiglu_bwd[(grad.numel() // width,)](
            grad,
            gu,
            gamma,
            dgu,
            dgamma,
            width,
            gc,
            uc,
            triton.next_power_of_2(width),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return dgu, dgamma


@triton.jit
def _sigmoid_gated_value(Value, Gate, Out, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(Value + i, i < N, other=0).to(tl.float32)
    gate = tl.load(Gate + i, i < N, other=0).to(tl.float32)
    s = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-gate))
    tl.store(Out + i, value * s, i < N)


def gated_value(value, gate):
    out = torch.empty_like(value)
    if out.numel():
        _sigmoid_gated_value[(triton.cdiv(out.numel(), 512),)](
            value,
            gate,
            out,
            out.numel(),
            512,
            enable_fp_fusion=False,
        )
    return out
