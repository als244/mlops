"""Rotate a head prefix and preserve the remaining channels in a single pass."""

from __future__ import annotations

import torch

from .rope import _validate_tables, rope_backward, rope_forward, tl, triton

if triton is not None:

    @triton.jit
    def _partial_rope_table_kernel(
        X,
        Y,
        POS,
        COS,
        SIN,
        N,
        HEADS: tl.constexpr,
        WIDTH: tl.constexpr,
        ROTARY: tl.constexpr,
        SIGN: tl.constexpr,
        ROWS: tl.constexpr,
        PAIRS: tl.constexpr,
        TAIL: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        pos = tl.load(POS + row // HEADS, row < N, other=0).to(tl.int64)
        col = tl.arange(0, PAIRS)
        mask = (row[:, None] < N) & (col[None, :] < ROTARY // 2)
        table = pos[:, None] * ROTARY + col[None, :]
        cosine = tl.load(COS + table, mask, 0.0).to(tl.float32)
        sine = tl.load(SIN + table, mask, 0.0).to(tl.float32) * SIGN
        lo = row[:, None] * WIDTH + col[None, :]
        hi = lo + ROTARY // 2
        x = tl.load(X + lo, mask, 0.0).to(tl.float32)
        y = tl.load(X + hi, mask, 0.0).to(tl.float32)
        tl.store(Y + lo, x * cosine - y * sine, mask)
        tl.store(Y + hi, y * cosine + x * sine, mask)
        if ROTARY < WIDTH:
            for start in range(ROTARY, WIDTH, TAIL):
                tail = start + tl.arange(0, TAIL)
                active = (row[:, None] < N) & (tail[None, :] < WIDTH)
                offsets = row[:, None] * WIDTH + tail[None, :]
                tl.store(Y + offsets, tl.load(X + offsets, active, 0.0), active)


def _partial(x, positions, base, rotary_dim, cosine, sine, sign, out):
    width = x.shape[-1]
    if not 0 < rotary_dim <= width or rotary_dim % 2:
        raise ValueError("rotary_dim must be positive, even and within the head")
    _validate_tables(x[..., :rotary_dim], positions, cosine, sine)
    if triton is not None and x.is_cuda and x.is_contiguous() and rotary_dim <= 65536:
        count = x.numel() // width
        if out is None:
            out = torch.empty_like(x)
        if not count:
            return out
        if not positions.numel() or count % positions.numel():
            raise ValueError("positions must identify complete groups of heads")
        pairs = triton.next_power_of_2(rotary_dim // 2)
        tail = min(1024, triton.next_power_of_2(max(1, width - rotary_dim)))
        rows = max(1, min(32, 1024 // max(pairs, tail)))
        _partial_rope_table_kernel[(triton.cdiv(count, rows),)](
            x,
            out,
            positions.contiguous(),
            cosine.contiguous(),
            sine.contiguous(),
            count,
            count // positions.numel(),
            width,
            rotary_dim,
            sign,
            rows,
            pairs,
            tail,
        )
        return out
    output = x.clone() if out is None else out.copy_(x)
    rotate = rope_forward if sign > 0 else rope_backward
    output[..., :rotary_dim].copy_(
        rotate(
            x[..., :rotary_dim].contiguous(),
            positions,
            float(base),
            cosine,
            sine,
            variant="triton_table",
        )
    )
    return output


def partial_rope_forward(
    x, positions, base, rotary_dim, cosine_table, sine_table, *, out=None
):
    return _partial(x, positions, base, rotary_dim, cosine_table, sine_table, 1.0, out)


def partial_rope_backward(
    grad_output, positions, base, rotary_dim, cosine_table, sine_table, *, out=None
):
    return _partial(
        grad_output, positions, base, rotary_dim, cosine_table, sine_table, -1.0, out
    )
