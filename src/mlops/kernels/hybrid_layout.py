"""Layout-aware normalization and packed depthwise convolution.

The convolution reads strided inputs directly and reconstructs preactivations
in registers with the FLA adapter's rounding. Trainable weights use one
gradient partial per 64-token tile.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _l2_strided_fwd(
    X,
    Y,
    R,
    N,
    EPS: tl.constexpr,
    D: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    SD: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    remainder = row
    offset = tl.full((BT,), 0, tl.int64)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        offset += (remainder % SHAPE[axis]) * STRIDES[axis]
        remainder //= SHAPE[axis]
    col = tl.arange(0, BD)
    mask = (row[:, None] < N) & (col[None, :] < D)
    x = tl.load(X + offset[:, None] + col[None, :] * SD, mask, other=0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, 1) + EPS)
    tl.store(Y + row[:, None] * D + col[None, :], x * rstd[:, None], mask)
    tl.store(R + row, rstd, row < N)


def strided_l2_forward(x, eps, *, output=None):
    if output is None:
        output = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    rstd = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
    rows = x.numel() // x.shape[-1]
    if rows:
        _l2_strided_fwd[(triton.cdiv(rows, 32),)](
            x,
            output,
            rstd,
            rows,
            float(eps),
            x.shape[-1],
            tuple(x.shape[:-1]),
            tuple(x.stride()[:-1]),
            x.stride(-1),
            BT=32,
            BD=triton.next_power_of_2(x.shape[-1]),
            num_warps=4,
        )
    return output, rstd


@triton.jit
def _causal_tile(CU, CHUNKS, ti, T, PACKED: tl.constexpr, BT: tl.constexpr):
    if PACKED:
        seq = tl.load(CHUNKS + 2 * ti)
        tile = tl.load(CHUNKS + 2 * ti + 1)
        begin = tl.load(CU + seq).to(tl.int64)
        end = tl.load(CU + seq + 1).to(tl.int64)
    else:
        tile = ti
        begin = tl.full((), 0, tl.int64)
        end = T
    return begin, end, begin + tile.to(tl.int64) * BT


@triton.jit
def _causal_pre(
    X,
    WGT,
    row,
    col,
    active,
    begin,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    CHANNEL_OFFSET: tl.constexpr,
):
    pre = tl.full((row.shape[0], col.shape[0]), 0, tl.float32)
    for tap in tl.static_range(W):
        source = row + tap - W + 1
        x = tl.load(
            X
            + source[:, None] * SX0
            + (col[None, :] + CHANNEL_OFFSET).to(tl.int64) * SX1,
            (active & (source >= begin))[:, None] & (col[None, :] < D),
            other=0,
        ).to(tl.float32)
        weight = tl.load(
            WGT + (col + CHANNEL_OFFSET).to(tl.int64) * SW0 + tap * SW1,
            col < D,
            other=0,
        ).to(tl.float32)
        pre += x * weight[None, :]
    return pre


@triton.jit
def _causal_conv_silu_wide_fwd(
    X,
    WGT,
    Y,
    CU,
    CHUNKS,
    T,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    PACKED: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    begin, end, base = _causal_tile(CU, CHUNKS, tl.program_id(1), T, PACKED, BT)
    row = base + tl.arange(0, BT)
    col = tl.program_id(0) * BC + tl.arange(0, BC)
    pre = _causal_pre(X, WGT, row, col, row < end, begin, SX0, SX1, SW0, SW1, D, W, 0)
    tl.store(
        Y + row[:, None] * D + col[None, :],
        pre * tl.sigmoid(pre),
        (row < end)[:, None] & (col < D)[None, :],
    )


def _causal_chunks(tokens, cumulative, chunks):
    packed = cumulative.numel() != 0
    if packed and chunks is None:
        from fla.ops.utils import prepare_chunk_indices

        chunks = prepare_chunk_indices(cumulative, 64)
    return packed, chunks, len(chunks) if packed else triton.cdiv(tokens, 64)


def causal_silu_wide_forward(x, weight, cumulative, chunks):
    """Use 64-bit source and destination offsets for long strided projections."""
    tokens, channels = x.shape
    packed, chunks, tiles = _causal_chunks(tokens, cumulative, chunks)
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    if tiles:
        _causal_conv_silu_wide_fwd[(triton.cdiv(channels, 32), tiles)](
            x,
            weight,
            output,
            cumulative,
            chunks,
            tokens,
            *x.stride(),
            weight.stride(0),
            weight.stride(-1),
            channels,
            weight.shape[-1],
            packed,
            BT=64,
            BC=32,
            num_warps=4,
        )
    return output


@triton.jit
def _causal_conv_silu_backward(
    X,
    WGT,
    DY,
    DX,
    CU,
    CHUNKS,
    T,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    SY0: tl.constexpr,
    SY1: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    PACKED: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BR: tl.constexpr,
    CHANNEL_OFFSET: tl.constexpr = 0,
    PARTIAL_DW=None,
    DX_STRIDES: tl.constexpr = None,
):
    ci, ti = tl.program_id(0), tl.program_id(1)
    begin, end, base = _causal_tile(CU, CHUNKS, ti, T, PACKED, BT)
    col = ci * BC + tl.arange(0, BC)
    row = base + tl.arange(0, BR)
    active = (tl.arange(0, BR) < BT + W - 1) & (row < end)
    pre = _causal_pre(
        X, WGT, row, col, active, begin, SX0, SX1, SW0, SW1, D, W, CHANNEL_OFFSET
    )
    # FLA's backward recomputes and stores preactivation in the input dtype.
    # Keep that rounding boundary even though this kernel avoids the store.
    pre = pre.to(X.dtype.element_ty).to(tl.float32)
    sig = tl.sigmoid(pre)
    dy = tl.load(
        DY + row[:, None] * SY0 + col[None, :].to(tl.int64) * SY1,
        active[:, None] & (col[None, :] < D),
        other=0,
    ).to(tl.float32)
    dpre = dy * sig * (1.0 + pre * (1.0 - sig))
    dx = tl.full((BT, BC), 0, tl.float32)
    out_local = tl.arange(0, BT)
    out_row = base + out_local
    if PARTIAL_DW is not None:
        x_tile = tl.load(
            X + out_row[:, None] * SX0 + col[None, :].to(tl.int64) * SX1,
            (out_row < end)[:, None] & (col < D)[None, :],
            other=0,
        ).to(tl.float32)
    for tap in tl.static_range(W):
        index = (out_local[:, None] + tap) + tl.full((1, BC), 0, tl.int32)
        shifted = tl.gather(dpre, index, axis=0)
        weight = tl.load(
            WGT + (col + CHANNEL_OFFSET).to(tl.int64) * SW0 + (W - 1 - tap) * SW1,
            col < D,
            other=0,
        ).to(tl.float32)
        dx += shifted * weight[None, :]
        if PARTIAL_DW is not None:
            dw = tl.sum(x_tile * shifted, 0)
            offset = (ti.to(tl.int64) * D + col) * W + W - 1 - tap
            tl.store(PARTIAL_DW + offset, dw, col < D)
    if DX_STRIDES is None:
        dx_offset = out_row[:, None] * D + col[None, :]
    else:
        dx_offset = (
            out_row[:, None] * DX_STRIDES[0] + col[None, :].to(tl.int64) * DX_STRIDES[1]
        )
    tl.store(
        DX + dx_offset,
        dx,
        (out_row[:, None] < end) & (col[None, :] < D),
    )


def _causal_silu_backward(
    grad_output, x, weight, cumulative, chunk_indices, *, weight_gradient
):
    packed, chunk_indices, tiles = _causal_chunks(x.shape[0], cumulative, chunk_indices)
    dx = torch.empty_like(
        x,
        memory_format=torch.preserve_format
        if weight_gradient
        else torch.contiguous_format,
    )
    partial = (
        x.new_empty((tiles, x.shape[1], weight.shape[-1]), dtype=torch.float32)
        if weight_gradient
        else None
    )
    if tiles:
        _causal_conv_silu_backward[(triton.cdiv(x.shape[1], 32), tiles)](
            x,
            weight,
            grad_output,
            dx,
            cumulative,
            chunk_indices,
            x.shape[0],
            *x.stride(),
            *grad_output.stride(),
            weight.stride(0),
            weight.stride(-1),
            x.shape[1],
            weight.shape[-1],
            packed,
            BT=64,
            BC=32,
            BR=triton.next_power_of_2(64 + weight.shape[-1] - 1),
            PARTIAL_DW=partial,
            DX_STRIDES=dx.stride() if weight_gradient else None,
            num_warps=4,
        )
    return dx, partial


def causal_silu_input_backward(grad_output, x, weight, cumulative, chunk_indices=None):
    """Input gradient only; no global preactivation or partial weight gradients."""
    return _causal_silu_backward(
        grad_output, x, weight, cumulative, chunk_indices, weight_gradient=False
    )[0]


def causal_silu_wide_backward(grad_output, x, weight, cumulative, chunks):
    dx, partial = _causal_silu_backward(
        grad_output, x, weight, cumulative, chunks, weight_gradient=True
    )
    return dx, partial.sum(0).to(weight.dtype).unsqueeze(1)


@triton.jit
def _causal_silu_qkv_input_bwd(
    X,
    WGT,
    DQ,
    DK,
    DV,
    DXQ,
    DXK,
    DXV,
    CU,
    CHUNKS,
    T,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    SQ0: tl.constexpr,
    SQ1: tl.constexpr,
    SK0: tl.constexpr,
    SK1: tl.constexpr,
    SV0: tl.constexpr,
    SV1: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    CQ: tl.constexpr,
    CK: tl.constexpr,
    CV: tl.constexpr,
    W: tl.constexpr,
    PACKED: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BR: tl.constexpr,
):
    part = tl.program_id(2)
    if part == 0:
        _causal_conv_silu_backward(
            X,
            WGT,
            DQ,
            DXQ,
            CU,
            CHUNKS,
            T,
            SX0,
            SX1,
            SQ0,
            SQ1,
            SW0,
            SW1,
            CQ,
            W,
            PACKED,
            BT,
            BC,
            BR,
            CHANNEL_OFFSET=0,
        )
    elif part == 1:
        _causal_conv_silu_backward(
            X,
            WGT,
            DK,
            DXK,
            CU,
            CHUNKS,
            T,
            SX0,
            SX1,
            SK0,
            SK1,
            SW0,
            SW1,
            CK,
            W,
            PACKED,
            BT,
            BC,
            BR,
            CHANNEL_OFFSET=CQ,
        )
    else:
        _causal_conv_silu_backward(
            X,
            WGT,
            DV,
            DXV,
            CU,
            CHUNKS,
            T,
            SX0,
            SX1,
            SV0,
            SV1,
            SW0,
            SW1,
            CV,
            W,
            PACKED,
            BT,
            BC,
            BR,
            CHANNEL_OFFSET=CQ + CK,
        )


def causal_silu_qkv_input_backward(dq, dk, dv, packed, weight, cumulative, chunks=None):
    """No gradient concatenation or projection-gradient repacking buffers."""
    is_packed = cumulative.numel() != 0
    if is_packed and chunks is None:
        from fla.ops.utils import prepare_chunk_indices

        chunks = prepare_chunk_indices(cumulative, 64)
    tiles = len(chunks) if is_packed else triton.cdiv(packed.shape[0], 64)
    grads = (dq, dk, dv)
    channels = tuple(g.shape[1] for g in grads)
    outputs = tuple(torch.empty(g.shape, device=g.device, dtype=g.dtype) for g in grads)
    if tiles:
        _causal_silu_qkv_input_bwd[(triton.cdiv(max(channels), 32), tiles, 3)](
            packed,
            weight,
            *grads,
            *outputs,
            cumulative,
            chunks,
            packed.shape[0],
            *packed.stride(),
            *dq.stride(),
            *dk.stride(),
            *dv.stride(),
            weight.stride(0),
            weight.stride(-1),
            *channels,
            weight.shape[-1],
            is_packed,
            BT=64,
            BC=32,
            BR=triton.next_power_of_2(64 + weight.shape[-1] - 1),
            num_warps=4,
        )
    return outputs
