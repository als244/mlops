"""Register-local mixing and row derivatives for normalized cross-pass gates."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _message_gate_mix(
    X,
    M,
    F,
    G,
    Y,
    N,
    WIDTH: tl.constexpr,
    SX: tl.constexpr,
    SM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = i // WIDTH, i % WIDTH
    x = tl.load(X + row * SX[0] + col * SX[1], i < N, other=0).to(tl.float32)
    m = tl.load(M + row * SM[0] + col * SM[1], i < N, other=0).to(tl.float32)
    f = libdevice.tanh(tl.load(F + i, i < N, other=0))
    g = libdevice.tanh(tl.load(G + i, i < N, other=0))
    tl.store(Y + i, (1.0 - f) * x + g * m, i < N)


def message_gate_mix(state, message, forget, gain):
    width = state.shape[-1]
    mix = state.new_empty(state.shape, dtype=torch.float32)
    if mix.numel():
        x, m = state.reshape(-1, width), message.reshape(-1, width)
        _message_gate_mix[(triton.cdiv(mix.numel(), 256),)](
            x,
            m,
            forget,
            gain,
            mix,
            mix.numel(),
            width,
            x.stride(),
            m.stride(),
            256,
            enable_fp_fusion=False,
        )
    return mix


@triton.jit
def _message_gate_backward(
    DY,
    X,
    M,
    F,
    G,
    W,
    DX,
    DM,
    DW,
    D: tl.constexpr,
    EPS: tl.constexpr,
    SY: tl.constexpr,
    SX: tl.constexpr,
    SM: tl.constexpr,
    SW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    valid = col < D
    i = row * D + col
    x = tl.load(X + row * SX[0] + col * SX[1], valid, other=0).to(tl.float32)
    m = tl.load(M + row * SM[0] + col * SM[1], valid, other=0).to(tl.float32)
    grad = tl.load(DY + row * SY[0] + col * SY[1], valid, other=0).to(tl.float32)
    w = tl.load(W + col * SW, valid, other=0).to(tl.float32)
    forget = libdevice.tanh(tl.load(F + i, valid, other=0))
    gain = libdevice.tanh(tl.load(G + i, valid, other=0))
    keep = 1.0 - forget
    mix = keep * x + gain * m
    inv = libdevice.rsqrt(tl.div_rn(tl.sum(mix * mix, 0), D) + EPS)
    y = mix * inv
    scaled = grad * w
    dmix = (scaled - tl.div_rn(tl.sum(scaled * y, 0), D) * y) * inv
    tl.store(DX + i, dmix * keep, valid)
    tl.store(DM + i, dmix * gain, valid)
    # F and G are private GEMM outputs. Reuse each row for its projected gradient.
    tl.store(F + i, (1.0 - forget * forget) * (-(dmix * x)), valid)
    tl.store(G + i, (1.0 - gain * gain) * (dmix * m), valid)
    if DW is not None:
        tl.store(DW + i, grad * y, valid)


def backward_rows(grad, x, message, forget, gain, norm, eps, norm_grad):
    width = x.shape[-1]
    dy, state, msg = (t.reshape(-1, width) for t in (grad, x, message))
    dx, dm = x.new_empty(x.shape), message.new_empty(message.shape)
    dw = forget.new_empty(dy.shape) if norm_grad else None
    if dy.shape[0]:
        _message_gate_backward[(dy.shape[0],)](
            dy,
            state,
            msg,
            forget,
            gain,
            norm,
            dx,
            dm,
            dw,
            width,
            eps,
            dy.stride(),
            state.stride(),
            msg.stride(),
            norm.stride(0),
            triton.next_power_of_2(width),
            enable_fp_fusion=False,
        )
    return dx, dm, forget, gain, dw.sum(0).to(norm.dtype) if norm_grad else None
