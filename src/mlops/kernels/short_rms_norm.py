"""Tiled RMSNorm for many contiguous rows with a shared feature gain."""

import triton
import triton.language as tl


@triton.jit
def fwd_rms_norm_head(
    X,
    W,
    Y,
    RSTD,
    rows,
    eps,
    WIDTH: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    GROUPS: tl.constexpr = 1,
):
    token = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    group = tl.program_id(1)
    row = token * GROUPS + group
    col = tl.arange(0, triton.next_power_of_2(WIDTH))
    offset = row[:, None] * WIDTH + col[None, :]
    valid = token < rows
    active = valid[:, None] & (col[None, :] < WIDTH)
    x = tl.load(X + offset, mask=active, other=0).to(tl.float32)
    weight = tl.load(W + group * WIDTH + col, mask=col < WIDTH, other=0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, 1) / WIDTH + eps)
    normalized = x * rstd[:, None]
    if ZERO_CENTERED:
        output = normalized * (1.0 + weight)[None, :]
    else:
        normalized = normalized.to(Y.dtype.element_ty).to(tl.float32)
        output = normalized * weight[None, :]
    tl.store(Y + offset, output, mask=active)
    tl.store(RSTD + row, rstd, mask=valid)


@triton.jit
def bwd_rms_norm_head(
    DY,
    X,
    W,
    RSTD,
    DX,
    DW_PARTIAL,
    rows,
    WIDTH: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    GROUPS: tl.constexpr = 1,
):
    tile = tl.program_id(0).to(tl.int64)
    token = tile * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    group = tl.program_id(1)
    row = token * GROUPS + group
    col = tl.arange(0, triton.next_power_of_2(WIDTH))
    offset = row[:, None] * WIDTH + col[None, :]
    valid = token < rows
    active = valid[:, None] & (col[None, :] < WIDTH)
    x = tl.load(X + offset, mask=active, other=0).to(tl.float32)
    dy = tl.load(DY + offset, mask=active, other=0).to(tl.float32)
    rstd = tl.load(RSTD + row, mask=valid, other=0).to(tl.float32)
    weight = tl.load(W + group * WIDTH + col, mask=col < WIDTH, other=0).to(tl.float32)
    normalized = x * rstd[:, None]
    if ZERO_CENTERED:
        dnorm = dy * (1.0 + weight)[None, :]
        dweight = dy * normalized
    else:
        # Preserve the casts through the activation dtype in the ordinary VJP.
        dtype = DX.dtype.element_ty
        dnorm = (dy * weight[None, :]).to(dtype).to(tl.float32)
        rounded = normalized.to(dtype).to(tl.float32)
        dweight = (dy * rounded).to(dtype).to(tl.float32)
    correction = tl.sum(dnorm * normalized, 1) / WIDTH
    dx = rstd[:, None] * (dnorm - normalized * correction[:, None])
    tl.store(DX + offset, dx, mask=active)
    # Each tile owns one partial per feature. Accumulate in registers and
    # write it once, including for a partial tile at the end of the input.
    if DW_PARTIAL is not None:
        tl.store(
            DW_PARTIAL + (tile * GROUPS + group) * WIDTH + col,
            tl.sum(dweight, 0),
            mask=col < WIDTH,
        )
