"""Frozen NVFP4 and MXFP8 expert weights for floating-point and checkpoint GEMMs."""

import torch
import triton
import triton.language as tl

from .microscaling.blocks import _mxfp8_block
from .microscaling.product import (
    _power_of_two,
    _unpack_e2m1,
    quantize_into,
    scaled_grouped_mm_out,
)
from .moe_grouped_gemm import _tile_prefix, _tiles, grouped_mm_out

_DECODE_WORKSPACE_BYTES = 128 << 20
_DGRAD_CHUNK_ROWS = 16_384


@triton.jit
def _e4m3(byte, HARDWARE: tl.constexpr):
    if HARDWARE:
        return byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    exponent = ((byte >> 3) & 15).to(tl.int32)
    mantissa = (byte & 7).to(tl.float32)
    magnitude = tl.where(
        exponent == 0,
        mantissa * (2.0**-9),
        (1.0 + mantissa * 0.125) * tl.exp2((exponent - 7).to(tl.float32)),
    )
    value = tl.where(byte >= 128, -magnitude, magnitude)
    return tl.where((byte & 127) == 127, float("nan"), value)


@triton.jit
def _stochastic_transpose_block(w, random):
    # Each output column has a new 32-value block along the transposed K axis.
    _, exp = _mxfp8_block(tl.trans(w))
    scale = _power_of_two(exp)
    z = tl.minimum(tl.abs(w) / scale[None, :], 448.0)
    # UE8M0 can represent blocks of zeros below the FP32 normal range.
    z = tl.where(w == 0, 0.0, z)
    exponent = ((z.to(tl.uint32, bitcast=True) >> 23) & 255).to(tl.int32) - 127
    ulp = tl.exp2((tl.maximum(exponent, -6) - 3).to(tl.float32))
    units = z / ulp
    lower = tl.floor(units)
    q = (lower + (random < units - lower).to(tl.float32)) * ulp
    return tl.where(w < 0, -q, q), exp


@triton.jit
def _requantize_transpose(w, random):
    q, exp = _stochastic_transpose_block(w, random)
    return q * _power_of_two(exp)[None, :]


@triton.jit
def _decode_weight(
    W,
    S,
    F,
    row,
    col,
    valid,
    FP4: tl.constexpr,
    HARDWARE: tl.constexpr,
    SW1: tl.constexpr,
    SW2: tl.constexpr,
    SS1: tl.constexpr,
    SS2: tl.constexpr,
):
    if FP4:
        byte = tl.load(W + row * SW1 + (col // 2) * SW2, valid, other=0)
        value = _unpack_e2m1(byte, col)
        scale = tl.load(S + row * SS1 + (col // 16) * SS2, valid, other=0)
        return value * _e4m3(scale, HARDWARE) * tl.load(F)
    value = tl.load(W + row * SW1 + col * SW2, valid, other=0)
    exponent = tl.load(S + row * SS1 + (col // 32) * SS2, valid, other=0)
    return _e4m3(value, HARDWARE) * _power_of_two(exponent)


@triton.jit
def _decode_expert_weights(
    W,
    S,
    F,
    Out,
    Offsets,
    first,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    SW: tl.constexpr,
    SS: tl.constexpr,
    SF: tl.constexpr,
    SO: tl.constexpr,
    FP4: tl.constexpr,
    HARDWARE: tl.constexpr,
    DGRAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    expert = tl.program_id(1).to(tl.int64)
    if tl.load(Offsets + expert) == tl.load(Offsets + expert + 1):
        return
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = index // COLS, index % COLS
    valid = index < ROWS * COLS
    weight = _decode_weight(
        W + expert * SW[0],
        S + expert * SS[0],
        F + expert * SF,
        row if DGRAD else row + first,
        col + first if DGRAD else col,
        valid,
        FP4,
        HARDWARE,
        SW[1],
        SW[2],
        SS[1],
        SS[2],
    )
    tl.store(Out + expert * SO[0] + row * SO[1] + col * SO[2], weight, valid)


def decoded_grouped_product(x, payload, scales, offsets, factor, transpose):
    """Decode each active weight once per projection into reusable output-column tiles."""
    experts, rows, packed = payload.shape
    cols = packed * (2 if factor is not None else 1)
    width, reduction = (cols, rows) if transpose else (rows, cols)
    output = x.new_empty((x.shape[0], width))
    if output.numel() == 0:
        return output
    if reduction == 0:
        return output.zero_()

    # Every slice computes complete dot products. Slicing the output dimension
    # avoids partial sums and lets both orientations write directly into output.
    capacity = max(
        1, _DECODE_WORKSPACE_BYTES // (experts * reduction * x.element_size())
    )
    tile_width = min(width, 1 << (capacity.bit_length() - 1))
    shape = (reduction, tile_width) if transpose else (tile_width, reduction)
    scratch = x.new_empty((experts, *shape))
    tiles = _tiles(
        max(1, x.shape[0] // experts), tile_width, reduction, x.dtype, x.device
    )
    prefix = _tile_prefix(offsets, tiles[0])
    hardware = torch.cuda.get_device_capability(x.device) >= (8, 9)
    for first in range(0, width, tile_width):
        size = min(tile_width, width - first)
        decoded = scratch[:, :, :size] if transpose else scratch[:, :size, :]
        _, tile_rows, tile_cols = decoded.shape
        _decode_expert_weights[(triton.cdiv(tile_rows * tile_cols, 1024), experts)](
            payload.view(torch.uint8),
            scales.view(torch.uint8),
            scales if factor is None else factor,
            decoded,
            offsets,
            first,
            tile_rows,
            tile_cols,
            payload.stride(),
            scales.stride(),
            0 if factor is None else factor.stride(0),
            decoded.stride(),
            factor is not None,
            hardware,
            transpose,
            1024,
        )
        rhs = decoded if transpose else decoded.transpose(1, 2)
        grouped_mm_out(x, rhs, offsets, output[:, first : first + size], prefix, tiles)
    return output


@triton.jit
def _groupwise_expert_gemm(
    X,
    W,
    S,
    F,
    Out,
    ENDS,
    PREFIX,
    SEED,
    E: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    SW2: tl.constexpr,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    SS2: tl.constexpr,
    SF: tl.constexpr,
    FP4: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    MX_DGRAD: tl.constexpr,
    HARDWARE_FP8: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile >= tl.load(PREFIX + E):
        return
    lo, hi = 0, E
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if tl.load(PREFIX + mid) <= tile:
            lo = mid
        else:
            hi = mid - 1
    expert = lo.to(tl.int64)
    m = (
        tl.load(ENDS + expert)
        + (tile - tl.load(PREFIX + expert)) * BM
        + tl.arange(0, BM)
    )
    end = tl.load(ENDS + expert + 1)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(0, K, BK):
        k = start + tl.arange(0, BK)
        x = tl.load(
            X + m[:, None].to(tl.int64) * SX0 + k[None, :] * SX1,
            (m[:, None] < end) & (k[None, :] < K),
            other=0,
        )
        if TRANSPOSE:
            row, col = k[:, None], n[None, :]
        else:
            row, col = n[None, :], k[:, None]
        valid = (k[:, None] < K) & (n[None, :] < N)
        w = _decode_weight(
            W + expert * SW0,
            S + expert * SS0,
            F + expert * SF,
            row,
            col,
            valid,
            FP4,
            HARDWARE_FP8,
            SW1,
            SW2,
            SS1,
            SS2,
        )
        if MX_DGRAD:
            gx, exponent = _mxfp8_block(x.to(tl.float32))
            x = (gx.to(tl.float32) * _power_of_two(exponent)[:, None]).to(tl.bfloat16)
            index = expert * K * N + k[:, None].to(tl.int64) * N + n[None, :]
            w = _requantize_transpose(
                w, tl.rand(tl.load(SEED).to(tl.uint32), index.to(tl.uint32))
            )
        acc = tl.dot(x, w.to(x.dtype), acc)
    tl.store(
        Out + m[:, None].to(tl.int64) * N + n[None, :],
        acc,
        (m[:, None] < end) & (n[None, :] < N),
    )


def grouped_product(x, payload, scales, offsets, factor, transpose, *, seed=None):
    experts, rows, packed_cols = payload.shape
    cols = packed_cols * (2 if factor is not None else 1)
    n, k = (cols, rows) if transpose else (rows, cols)
    bm, bn, bk = 16, 64, 32
    out = x.new_empty((x.shape[0], n))
    prefix = _tile_prefix(offsets, bm)
    grid = (triton.cdiv(x.shape[0], bm) + experts, triton.cdiv(n, bn))
    _groupwise_expert_gemm[grid](
        x,
        payload.view(torch.uint8),
        scales.view(torch.uint8),
        scales if factor is None else factor,
        out,
        offsets,
        prefix,
        offsets if seed is None else seed,
        experts,
        n,
        k,
        *x.stride(),
        *payload.stride(),
        *scales.stride(),
        0 if factor is None else factor.stride(0),
        factor is not None,
        transpose,
        seed is not None,
        torch.cuda.get_device_capability(x.device) >= (8, 9),
        bm,
        bn,
        bk,
    )
    return out


@triton.jit
def _mxfp8_dgrad_weight(
    W,
    S,
    F,
    Seed,
    Out,
    K: tl.constexpr,
    N: tl.constexpr,
    SW: tl.constexpr,
    SS: tl.constexpr,
    SF: tl.constexpr,
    FP4: tl.constexpr,
    HARDWARE: tl.constexpr,
    BN: tl.constexpr,
    PackedScales=None,
):
    expert = tl.program_id(2).to(tl.int64)
    k = tl.program_id(1) * 32 + tl.arange(0, 32)[:, None]
    n = tl.program_id(0) * BN + tl.arange(0, BN)[None, :]
    valid = (k < K) & (n < N)
    w = _decode_weight(
        W + expert * SW[0],
        S + expert * SS[0],
        F + expert * SF,
        k,
        n,
        valid,
        FP4,
        HARDWARE,
        SW[1],
        SW[2],
        SS[1],
        SS[2],
    )
    # The random draw is attached to a weight coordinate in the original bank.
    index = expert * K * N + k.to(tl.int64) * N + n
    q, exp = _stochastic_transpose_block(
        w, tl.rand(tl.load(Seed).to(tl.uint32), index.to(tl.uint32))
    )
    if PackedScales is None:
        tl.store(Out + index, q * _power_of_two(exp)[None, :], valid)
    else:
        # Store each transposed output feature's consecutive 32-value K blocks.
        tl.store(Out + (expert * N + n) * K + k, q, valid)
        column = tl.program_id(0) * BN + tl.arange(0, BN)
        tl.store(
            PackedScales + (expert * N + column) * (K // 32) + tl.program_id(1),
            exp,
            column < N,
        )


@triton.jit
def _mxfp8_dgrad_rows(X, Out, K: tl.constexpr, SX: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * SX[0] + col * SX[1], col < K, other=0).to(tl.float32)
    encoded, exponent = _mxfp8_block(tl.reshape(x, (BLOCK // 32, 32)))
    rounded = encoded.to(tl.float32) * _power_of_two(exponent)[:, None]
    tl.store(Out + row * K + col, tl.reshape(rounded, (BLOCK,)), col < K)


def _dgrad_bank(grad, payload, scales, factor, seed, block_scaled):
    experts, k, packed = payload.shape
    n = packed * (2 if factor is not None else 1)
    if block_scaled:
        weight = grad.new_empty((experts, n, k), dtype=torch.float8_e4m3fn)
        exponents = grad.new_empty((experts, n, k // 32), dtype=torch.uint8)
    else:
        weight = grad.new_empty((experts, k, n))
        exponents = None
    _mxfp8_dgrad_weight[(triton.cdiv(n, 128), triton.cdiv(k, 32), experts)](
        payload.view(torch.uint8),
        scales.view(torch.uint8),
        scales if factor is None else factor,
        seed,
        weight,
        k,
        n,
        payload.stride(),
        scales.stride(),
        0 if factor is None else factor.stride(0),
        factor is not None,
        torch.cuda.get_device_capability(grad.device) >= (8, 9),
        128,
        exponents,
    )
    return weight, exponents


def prequantized_dgrad(
    grad, payload, scales, offsets, factor, seed, *, block_scaled=False
):
    """Reuse the stochastic bank and bound row scratch across expert boundaries."""
    experts, k, packed = payload.shape
    n = packed * (2 if factor is not None else 1)
    weight, exponents = _dgrad_bank(grad, payload, scales, factor, seed, block_scaled)
    rows = grad.shape[0]
    capacity = min(rows, _DGRAD_CHUNK_ROWS)
    rounded = grad.new_empty((capacity, k), dtype=weight.dtype)
    row_scales = (
        grad.new_empty((capacity, k // 32), dtype=torch.uint8) if block_scaled else None
    )
    output = grad.new_empty((rows, n))
    rows_per_expert = max(1, rows // experts)
    if block_scaled:
        tiles = (64, 128, 128, 4) if rows_per_expert <= 64 else (128, 128, 128, 8)
    else:
        tiles = _tiles(rows_per_expert, n, k, grad.dtype, grad.device)
    for first in range(0, rows, _DGRAD_CHUNK_ROWS):
        count = min(rows - first, _DGRAD_CHUNK_ROWS)
        chunk = grad.narrow(0, first, count)
        scratch = rounded[:count]
        # Clipping preserves empty experts and experts crossing a chunk boundary.
        bounds = offsets if count == rows else (offsets - first).clamp_(0, count)
        destination = output.narrow(0, first, count)
        if block_scaled:
            scale_chunk = row_scales[:count]
            quantize_into(chunk, scratch, scale_chunk, None, False)
            scaled_grouped_mm_out(
                scratch,
                scale_chunk,
                None,
                weight,
                exponents,
                None,
                None,
                bounds,
                destination,
                True,
                False,
                tiles,
            )
        else:
            _mxfp8_dgrad_rows[(count,)](
                chunk, scratch, k, chunk.stride(), max(32, triton.next_power_of_2(k))
            )
            prefix = _tile_prefix(bounds, tiles[0])
            grouped_mm_out(scratch, weight, bounds, destination, prefix, tiles)
    return output
