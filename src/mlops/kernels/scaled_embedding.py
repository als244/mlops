"""Gather and decode E4M3 embedding rows, including CUDA-mapped host storage."""

import triton
import triton.language as tl

from .groupwise_experts import _e4m3


@triton.jit
def _scaled_fp8_embedding(
    TOKENS,
    DATA,
    SCALE,
    OUT,
    COUNT,
    VOCAB: tl.constexpr,
    WIDTH: tl.constexpr,
    HARDWARE: tl.constexpr,
    TILE: tl.constexpr,
):
    elements = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    mask = elements < COUNT * WIDTH
    rows = tl.load(TOKENS + elements // WIDTH, mask, other=0).to(tl.int64)
    valid = (rows >= 0) & (rows < VOCAB)
    tl.device_assert(~mask | valid, "embedding row out of range")
    byte = tl.load(DATA + rows * WIDTH + elements % WIDTH, mask & valid, other=0)
    value = _e4m3(byte, HARDWARE) * tl.load(SCALE).to(tl.float32)
    tl.store(OUT + elements, value, mask)
