"""Blend interleaved cross-pass messages without materializing activation casts."""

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
