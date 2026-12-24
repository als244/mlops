"""Standalone deterministic Triton grouped GEMM for expert segments.

Weights use the nn.Linear layout ``[experts, out, in]``: the forward computes
each segment's ``x @ weight[e].T``, the data gradient ``grad @ weight[e]``, and
the weight gradient ``grad.T @ x``.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


def _shared_memory_budget(device):
    # Reserve space for compiler scratch alongside the pipeline operands.
    return torch.cuda.get_device_properties(device).shared_memory_per_block_optin - 8192


def _tiles(rows, columns, reduction, dtype, device):
    """Bound tiles by matrix dimensions and the device's shared-memory limit.

    Low-rank projections must not pay for a 256-column tile. The same policy
    also keeps FP32 and smaller shared-memory devices within their launch limit.
    No token counts are copied from the device.
    """
    bm = min(128, max(16, triton.next_power_of_2(max(1, rows))))
    bn = min(256, max(16, triton.next_power_of_2(max(1, columns))))
    bk = min(64, max(16, triton.next_power_of_2(max(1, reduction))))
    element_size = torch.finfo(dtype).bits // 8
    budget = _shared_memory_budget(device)
    stages = 3
    if stages * (bm + bn) * bk * element_size > budget:
        stages = 2
    while stages * (bm + bn) * bk * element_size > budget:
        if bn > bm:
            bn //= 2
        elif bm > 16:
            bm //= 2
        else:
            bk //= 2
    warps = 4 if bm * bn <= 8192 else 8
    return bm, bn, bk, warps, stages


def _mm_config(rows, columns, reduction, dtype, device):
    """Select tiles and row grouping for the forward and input gradient only."""
    # Grouping pays off when both axes have multiple tiles to reuse. Keep
    # short expert segments and narrow LoRA projections on the ordinary grid.
    bm, bn, bk, warps, stages = 128, 128, 32, 4, 4
    if (
        dtype in (torch.bfloat16, torch.float16)
        and min(rows, columns, reduction) >= 256
        and stages * (bm + bn) * bk * 2 <= _shared_memory_budget(device)
    ):
        return (bm, bn, bk, warps, stages), 8
    return _tiles(rows, columns, reduction, dtype, device), 1


if triton is not None:

    @triton.jit
    def _grouped_mm_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        offsets_ptr,
        tile_prefix_ptr,
        n_dim,
        k_dim,
        experts,
        stride_am,
        stride_ak,
        stride_be,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        FP32_PRECISION: tl.constexpr,
        GROUP_M: tl.constexpr = 1,
        order=None,
        TOP_K: tl.constexpr = 1,
        ORDER_STRIDE: tl.constexpr = 1,
        PAIR: tl.constexpr = False,
        INPUT_BRANCH: tl.constexpr = 0,
        WEIGHT_BRANCH: tl.constexpr = 0,
        OUTPUT_BRANCH: tl.constexpr = 0,
        base=None,
        SCALE: tl.constexpr = 1.0,
    ):
        if PAIR:
            branch = tl.program_id(2)
            a_ptr += branch * INPUT_BRANCH
            b_ptr += branch * WEIGHT_BRANCH
            c_ptr += branch * OUTPUT_BRANCH
            if base is not None:
                base += branch * OUTPUT_BRANCH
        if GROUP_M > 1:
            # Sweep all columns of one row group before moving to the next.
            program_m = tl.program_id(1) * GROUP_M + tl.program_id(0) % GROUP_M
            program_n = tl.program_id(0) // GROUP_M
        else:
            program_m = tl.program_id(0)
            program_n = tl.program_id(1)
        total_tiles = tl.load(tile_prefix_ptr + experts)
        if program_m >= total_tiles:
            return
        low = 0
        high = experts
        while low < high:
            middle = (low + high + 1) // 2
            if tl.load(tile_prefix_ptr + middle) <= program_m:
                low = middle
            else:
                high = middle - 1
        expert = low
        segment_end = tl.load(offsets_ptr + expert + 1).to(tl.int64)
        row_start = (
            tl.load(offsets_ptr + expert).to(tl.int64)
            + (program_m - tl.load(tile_prefix_ptr + expert)).to(tl.int64) * BM
        )
        rows = row_start + tl.arange(0, BM).to(tl.int64)
        row_mask = rows < segment_end
        input_rows = rows
        if order is not None:
            input_rows = (
                tl.load(order + rows * ORDER_STRIDE, row_mask, other=0) // TOP_K
            ).to(tl.int64)
        columns = (program_n * BN + tl.arange(0, BN)).to(tl.int64)
        column_mask = columns < n_dim
        accumulator = tl.zeros((BM, BN), dtype=tl.float32)
        b_base = b_ptr + expert.to(tl.int64) * stride_be
        for offset in range(0, k_dim, BK):
            reduction = (offset + tl.arange(0, BK)).to(tl.int64)
            reduction_mask = reduction < k_dim
            a = tl.load(
                a_ptr
                + input_rows[:, None] * stride_am
                + reduction[None, :] * stride_ak,
                mask=row_mask[:, None] & reduction_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                b_base + reduction[:, None] * stride_bk + columns[None, :] * stride_bn,
                mask=reduction_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            accumulator = tl.dot(a, b, accumulator, input_precision=FP32_PRECISION)
        offset = rows[:, None] * stride_cm + columns[None, :] * stride_cn
        mask = row_mask[:, None] & column_mask[None, :]
        result = accumulator.to(c_ptr.dtype.element_ty)
        if SCALE != 1.0:
            result = (result * SCALE).to(c_ptr.dtype.element_ty)
        if base is not None:
            result = result + tl.load(base + offset, mask, other=0)
        tl.store(c_ptr + offset, result, mask=mask)

    @triton.jit
    def _grouped_wgrad_kernel(
        left_ptr,
        right_ptr,
        output_ptr,
        offsets_ptr,
        k_dim,
        n_dim,
        stride_lm,
        stride_lk,
        stride_rm,
        stride_rn,
        stride_oe,
        stride_ok,
        stride_on,
        BI: tl.constexpr,
        BJ: tl.constexpr,
        BK: tl.constexpr,
        FP32_PRECISION: tl.constexpr,
        order=None,
        TOP_K: tl.constexpr = 1,
        ORDER_STRIDE: tl.constexpr = 1,
        ACCUMULATE: tl.constexpr = False,
    ):
        """``output[e] = left.T @ right`` over expert ``e``'s rows."""
        expert = tl.program_id(0).to(tl.int64)
        rows_start = tl.load(offsets_ptr + expert).to(tl.int64)
        rows_end = tl.load(offsets_ptr + expert + 1).to(tl.int64)
        inner = (tl.program_id(1) * BI + tl.arange(0, BI)).to(tl.int64)
        outer = (tl.program_id(2) * BJ + tl.arange(0, BJ)).to(tl.int64)
        inner_mask = inner < k_dim
        outer_mask = outer < n_dim
        accumulator = tl.zeros((BI, BJ), dtype=tl.float32)
        for row in range(rows_start, rows_end, BK):
            reduction = row + tl.arange(0, BK).to(tl.int64)
            reduction_mask = reduction < rows_end
            input_rows = reduction
            if order is not None:
                input_rows = (
                    tl.load(order + reduction * ORDER_STRIDE, reduction_mask, other=0)
                    // TOP_K
                ).to(tl.int64)
            left = tl.load(
                left_ptr + reduction[None, :] * stride_lm + inner[:, None] * stride_lk,
                mask=reduction_mask[None, :] & inner_mask[:, None],
                other=0.0,
            )
            right = tl.load(
                right_ptr
                + input_rows[:, None] * stride_rm
                + outer[None, :] * stride_rn,
                mask=reduction_mask[:, None] & outer_mask[None, :],
                other=0.0,
            )
            accumulator = tl.dot(
                left, right, accumulator, input_precision=FP32_PRECISION
            )
        pointer = (
            output_ptr
            + expert * stride_oe
            + inner[:, None] * stride_ok
            + outer[None, :] * stride_on
        )
        mask = inner_mask[:, None] & outer_mask[None, :]
        result = accumulator.to(output_ptr.dtype.element_ty)
        if ACCUMULATE:
            # Round the fresh product exactly as the ordinary store would before adding.
            result = tl.load(pointer, mask, other=0) + result
        tl.store(pointer, result, mask=mask)


def _tile_prefix(offsets, block_rows):
    counts = offsets[1:] - offsets[:-1]
    tiles = (counts + (block_rows - 1)) // block_rows
    prefix = torch.zeros_like(offsets)
    prefix[1:].copy_(torch.cumsum(tiles, 0).to(offsets.dtype))
    return prefix


def _native_torch(x, weight, offsets, dgrad=False):
    """Each expert's ``x @ weight[e].T`` over its rows; ``x @ weight[e]`` for
    ``dgrad``."""
    output_width = weight.shape[2] if dgrad else weight.shape[1]
    output = torch.zeros((x.shape[0], output_width), dtype=x.dtype, device=x.device)
    row_experts = torch.searchsorted(
        offsets[1:].contiguous(),
        torch.arange(x.shape[0], device=x.device, dtype=offsets.dtype),
        right=True,
    )
    for expert in range(weight.shape[0]):
        product = x @ (weight[expert] if dgrad else weight[expert].T)
        output.copy_(torch.where((row_experts == expert).unsqueeze(1), product, output))
    return output


def grouped_mm_out(
    x, rhs, offsets, output, prefix, tiles, *, order=None, top_k=1, group_m=1
):
    """Launch the grouped product with [expert, K, N] strides into an output view."""
    bm, bn, bk, warps, stages = tiles
    experts, in_dim, out_dim = rhs.shape
    row_tiles = triton.cdiv(output.shape[0], bm) + experts
    column_tiles = triton.cdiv(out_dim, bn)
    # CUDA limits grid.y to 65535. Keep large row grids on the x axis.
    if group_m > 1 and triton.cdiv(row_tiles, group_m) <= 65535:
        # Round up the final group. The prefix check skips all padded rows.
        grid = (group_m * column_tiles, triton.cdiv(row_tiles, group_m))
    else:
        group_m = 1
        grid = (row_tiles, column_tiles)
    _grouped_mm_kernel[grid](
        x,
        rhs,
        output,
        offsets,
        prefix,
        out_dim,
        in_dim,
        experts,
        x.stride(0),
        x.stride(1),
        *rhs.stride(),
        output.stride(0),
        output.stride(1),
        order=order,
        TOP_K=top_k,
        ORDER_STRIDE=1 if order is None else order.stride(0),
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP_M=group_m,
        num_warps=warps,
        num_stages=stages,
        FP32_PRECISION=(
            "ieee" if torch.get_float32_matmul_precision() == "highest" else "tf32"
        ),
    )


def _grouped_mm(x, rhs, offsets, *, order=None, top_k=1):
    rows = x.shape[0] if order is None else order.numel()
    experts, reduction, width = rhs.shape
    output = x.new_empty((rows, width))
    tiles, group_m = _mm_config(
        max(1, rows // experts), width, reduction, x.dtype, x.device
    )
    prefix = _tile_prefix(offsets, tiles[0])
    grouped_mm_out(
        x,
        rhs,
        offsets,
        output,
        prefix,
        tiles,
        order=order,
        top_k=top_k,
        group_m=group_m,
    )
    return output


def grouped_mm_forward(x, weight, offsets, *, order=None, top_k=1):
    """Multiply by each expert's transposed [out, in] weight, optionally gathering tokens."""
    if triton is None or not x.is_cuda:
        if order is not None:
            x = x.index_select(0, order // top_k)
        return _native_torch(x, weight, offsets)
    return _grouped_mm(x, weight.transpose(1, 2), offsets, order=order, top_k=top_k)


def grouped_mm_dgrad(grad, weight, offsets):
    """Multiply by each expert's [out, in] weight to compute input gradients."""
    if triton is None or not grad.is_cuda:
        return _native_torch(grad, weight, offsets, dgrad=True)
    return _grouped_mm(grad, weight, offsets)


def grouped_mm_wgrad(
    x,
    grad,
    offsets,
    weight_shape,
    dtype=None,
    *,
    order=None,
    top_k=1,
    destination=None,
    out=None,
):
    """Each expert's ``grad.T @ x`` over its rows -- the ``[experts, out, in]``
    weight gradient of :func:`grouped_mm_forward` -- summed at fp32 and
    returned at ``dtype``, ``x``'s when ``None``. The optional order maps
    each gradient row to its input token row as in grouped_mm_forward.
    A destination accumulates into existing gradients. An out view receives
    the fresh product, including when it is a strided slice of a packed bank.
    """
    if destination is not None and out is not None:
        raise ValueError("specify either destination or out")
    output = destination if out is None else out
    if output is None:
        output = x.new_empty(weight_shape, dtype=dtype or x.dtype)
    if triton is not None and x.is_cuda:
        bi, bj, bk, warps, stages = _tiles(
            weight_shape[1],
            weight_shape[2],
            max(1, grad.shape[0] // weight_shape[0]),
            x.dtype,
            x.device,
        )
        _grouped_wgrad_kernel[
            (
                weight_shape[0],
                triton.cdiv(weight_shape[1], bi),
                triton.cdiv(weight_shape[2], bj),
            )
        ](
            grad,
            x,
            output,
            offsets,
            weight_shape[1],
            weight_shape[2],
            grad.stride(0),
            grad.stride(1),
            x.stride(0),
            x.stride(1),
            output.stride(0),
            output.stride(1),
            output.stride(2),
            order=order,
            TOP_K=top_k,
            ORDER_STRIDE=1 if order is None else order.stride(0),
            ACCUMULATE=destination is not None,
            BI=bi,
            BJ=bj,
            BK=bk,
            num_warps=warps,
            num_stages=stages,
            FP32_PRECISION=(
                "ieee" if torch.get_float32_matmul_precision() == "highest" else "tf32"
            ),
        )
        return output
    if order is not None:
        x = x.index_select(0, order // top_k)
    row_experts = torch.searchsorted(
        offsets[1:].contiguous(),
        torch.arange(x.shape[0], device=x.device, dtype=offsets.dtype),
        right=True,
    )
    for expert in range(weight_shape[0]):
        selected = (row_experts == expert).unsqueeze(1).to(grad.dtype)
        product = (grad * selected).T.to(output.dtype) @ x.to(output.dtype)
        if destination is None:
            output[expert].copy_(product)
        else:
            output[expert].add_(product)
    return output


def paired_mm(
    x,
    weight,
    offsets,
    *,
    dgrad=False,
    interleaved=False,
    order=None,
    top_k=1,
    base=None,
    scale=1.0,
):
    """Two independent rank projections in one launch, optionally adding a base.

    The token features are [gate | up]. Expert rows in weight and the full
    projection are either [gate | up] or [gate0, up0, ...] (Sonic/Quack).
    A gather reads the projected tokens without duplicating them for top-k.
    """
    experts, width, rank = weight.shape
    rows = x.shape[0] if order is None else order.numel()
    half = width // 2
    if triton is None or not x.is_cuda:
        if order is not None:
            x = x.index_select(0, order // top_k)
        values = []
        for i in range(2):
            idx = slice(i, None, 2) if interleaved else slice(i * half, (i + 1) * half)
            features = x[:, idx] if dgrad else x[:, i * rank : (i + 1) * rank]
            values.append(_native_torch(features, weight[:, idx], offsets, dgrad))
        if interleaved and not dgrad:
            result = torch.stack(values, -1).flatten(1)
        else:
            result = torch.cat(values, -1)
        return result * scale if base is None else base + result * scale

    # Each branch is an ordinary grouped product with its own start/strides.
    first = weight[:, ::2] if interleaved else weight[:, :half]
    rhs = first if dgrad else first.mT
    _, reduction, columns = rhs.shape
    out = x.new_empty((rows, 2 * columns))
    if base is not None and (base.shape != out.shape or not base.is_contiguous()):
        raise ValueError("paired projection requires a matching contiguous base")
    step = 2 if interleaved else 1
    start = 1 if interleaved else half
    bm, bn, bk, warps, stages = _tiles(
        max(1, rows // experts), columns, reduction, x.dtype, x.device
    )
    prefix = _tile_prefix(offsets, bm)
    _grouped_mm_kernel[(triton.cdiv(rows, bm) + experts, triton.cdiv(columns, bn), 2)](
        x,
        rhs,
        out,
        offsets,
        prefix,
        columns,
        reduction,
        experts,
        x.stride(0),
        x.stride(1) * (step if dgrad else 1),
        *rhs.stride(),
        out.stride(0),
        1 if dgrad else step,
        BM=bm,
        BN=bn,
        BK=bk,
        FP32_PRECISION="ieee"
        if torch.get_float32_matmul_precision() == "highest"
        else "tf32",
        order=order,
        TOP_K=top_k,
        ORDER_STRIDE=1 if order is None else order.stride(0),
        PAIR=True,
        INPUT_BRANCH=(start if dgrad else rank) * x.stride(1),
        WEIGHT_BRANCH=start * weight.stride(1),
        OUTPUT_BRANCH=rank if dgrad else start,
        base=base,
        SCALE=scale,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def paired_wgrad(
    z, grad, offsets, out, *, interleaved=False, order=None, top_k=1, accumulate=False
):
    """Write the two grouped B gradients into disjoint views of one bank."""
    half = out.shape[1] // 2
    for i, low in enumerate(z.chunk(2, dim=-1)):
        idx = slice(i, None, 2) if interleaved else slice(i * half, (i + 1) * half)
        dst = out[:, idx]
        grouped_mm_wgrad(
            low,
            grad[:, idx],
            offsets,
            dst.shape,
            out.dtype,
            order=order,
            top_k=top_k,
            destination=dst if accumulate else None,
            out=None if accumulate else dst,
        )
    return out
