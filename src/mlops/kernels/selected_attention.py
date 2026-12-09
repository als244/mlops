"""Online softmax over selected causal key blocks, shared by all grouped heads."""

import torch
import triton
import triton.language as tl


def _selected_block_gqa_name(specialization):
    return (
        "mlops_selected_block_gqa_backward"
        if specialization.constants["BACKWARD"]
        else "mlops_selected_block_gqa_forward"
    )


@triton.jit(repr=_selected_block_gqa_name)
def _selected_block_gqa(
    Q,
    K,
    V,
    STARTS,
    OUT,
    LSE,
    DOUT,
    DQ,
    DK,
    DV,
    T: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    # One CTA owns a physical query and one group of query heads.
    token = tl.program_id(0)
    group = tl.program_id(1)
    batch = tl.program_id(2)
    h = tl.arange(0, HEAD_TILE)
    c = tl.arange(0, D)
    n = tl.arange(0, TILE)
    q_base = (batch.to(tl.int64) * T + token) * H + group * (H // G)
    q_offsets = (q_base + h[:, None]) * D + c[None, :]
    q_mask = h < H // G
    q = tl.load(Q + q_offsets, q_mask[:, None], 0)
    starts = STARTS + (batch.to(tl.int64) * T + token) * COUNT
    kv_base = (batch.to(tl.int64) * T * G + group) * D
    scale: tl.constexpr = D**-0.5
    acc = tl.zeros((HEAD_TILE, D), tl.float32)
    if BACKWARD:
        grad = tl.load(DOUT + q_offsets, q_mask[:, None], 0)
        out = tl.load(OUT + q_offsets, q_mask[:, None], 0)
        delta = tl.sum(grad.to(tl.float32) * out.to(tl.float32), 1)
        lse = tl.load(LSE + q_base + h, q_mask, float("inf"))
    else:
        maximum = tl.full((HEAD_TILE,), -1.0e30, tl.float32)
        denominator = tl.zeros((HEAD_TILE,), tl.float32)
    for tile in range(tl.cdiv(COUNT * BLOCK, TILE)):
        column = tile * TILE + n
        start = tl.load(starts + column // BLOCK, column < COUNT * BLOCK, -1)
        row = start + column % BLOCK
        valid = (start >= 0) & (row <= token)
        offsets = kv_base + row[:, None].to(tl.int64) * (G * D) + c[None, :]
        k = tl.load(K + offsets, valid[:, None], 0)
        v = tl.load(V + offsets, valid[:, None], 0)
        score = tl.where(valid[None, :], tl.dot(q, tl.trans(k)) * scale, -float("inf"))
        if BACKWARD:
            p = tl.exp(score - lse[:, None])
            p = tl.where(q_mask[:, None], p, 0.0)
            dp = tl.dot(grad, tl.trans(v))
            ds = (p * (dp - delta[:, None]) * scale).to(q.dtype)
            acc += tl.dot(ds, k)
            dk = tl.dot(tl.trans(ds), q)
            dv = tl.dot(tl.trans(p.to(q.dtype)), grad)
            tl.atomic_add(DK + offsets, dk, valid[:, None], sem="relaxed")
            tl.atomic_add(DV + offsets, dv, valid[:, None], sem="relaxed")
        else:
            new_max = tl.maximum(maximum, tl.max(score, 1))
            old_scale = tl.exp(maximum - new_max)
            p = tl.exp(score - new_max[:, None])
            acc = acc * old_scale[:, None] + tl.dot(p.to(q.dtype), v)
            denominator = denominator * old_scale + tl.sum(p, 1)
            maximum = new_max
    if BACKWARD:
        tl.store(DQ + q_offsets, acc, q_mask[:, None])
    else:
        result = acc / tl.where(denominator > 0.0, denominator, 1.0)[:, None]
        tl.store(OUT + q_offsets, result, q_mask[:, None])
        lse = tl.where(denominator > 0.0, maximum + tl.log(denominator), float("inf"))
        tl.store(LSE + q_base + h, lse, q_mask)


def apply(q, k, v, starts, block_size, *, grad=None, out=None, lse=None):
    batch, tokens, heads, width = q.shape
    groups = k.shape[2]
    backward = grad is not None
    if backward:
        dq = torch.empty_like(q)
        dk = torch.zeros(k.shape, device=k.device, dtype=torch.float32)
        dv = torch.zeros_like(dk)
    else:
        out = torch.empty_like(q)
        lse = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
        dq = dk = dv = None
    # At the published 256-wide GQA geometry, a 16-key backward tile reduces
    # register pressure on SM120. Forward keeps its wider online-softmax tile.
    small_backward_tile = (
        backward
        and width == 256
        and heads // groups == 8
        and starts.shape[-1] >= 512
        and torch.cuda.get_device_capability(q.device) == (12, 0)
    )
    _selected_block_gqa[(tokens, groups, batch)](
        q,
        k,
        v,
        starts,
        out,
        lse,
        grad,
        dq,
        dk,
        dv,
        tokens,
        heads,
        groups,
        width,
        starts.shape[-1],
        block_size,
        16 if small_backward_tile else 32,
        max(16, triton.next_power_of_2(heads // groups)),
        backward,
        num_warps=4,
    )
    return (dq, dk.to(k.dtype), dv.to(v.dtype)) if backward else (out, lse)


def block_scores(q, pooled, ends, positions, first, block_size, *, out=None):
    from .pooled_indexer import _pooled_scores_kernel

    count, heads, width = q.shape
    scores = (
        out
        if out is not None
        else torch.empty((count, pooled.shape[0]), device=q.device, dtype=torch.float32)
    )
    _pooled_scores_kernel[(triton.cdiv(count, 16), triton.cdiv(pooled.shape[0], 64))](
        q,
        pooled,
        None,
        scores,
        count,
        pooled.shape[0],
        first,
        q.stride(0),
        q.stride(1),
        0,
        0,
        1.0,
        1.0,
        block_size,
        heads,
        width,
        max(16, triton.next_power_of_2(width)),
        q.dtype == torch.float32,
        16,
        64,
        ends_ptr=ends,
        positions_ptr=positions,
    )
    return scores


@triton.jit
def _rank_starts(
    INPUT,
    ENDS,
    POS,
    OUT,
    first,
    pools,
    width,
    keep,
    BLOCK: tl.constexpr,
    COLS: tl.constexpr,
    TOP: tl.constexpr,
    SCORES: tl.constexpr,
    FINAL: tl.constexpr,
):
    """Select a tile's best candidates, or publish the final physical starts."""
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * COLS + tl.arange(0, COLS)
    offsets = row.to(tl.int64) * width + col
    minimum: tl.constexpr = -9223372036854775807 - 1
    if SCORES:
        score = tl.load(INPUT + offsets, col < width, -float("inf"))
        bits = score.to(tl.int32, bitcast=True)
        # Nonnegative scores sort by their bits. Ties prefer the earliest
        # physical candidate, including when the candidates span two tiles.
        ranked = (bits.to(tl.int64) << 32) | (pools - 1 - col).to(tl.uint32).to(
            tl.int64
        )
        ranked = tl.where(col < width, ranked, minimum)
    else:
        ranked = tl.load(INPUT + offsets, col < width, minimum)
    if TOP == 1:
        best = tl.expand_dims(tl.max(ranked, 0), 0)
    else:
        best = tl.topk(ranked, TOP)
    rank = tl.arange(0, TOP)
    if FINAL:
        candidate = pools - 1 - (best & 0xFFFFFFFF).to(tl.int32)
        valid = (best >= 0) & ((best >> 32) < 0x7F800000)
        end = tl.load(ENDS + candidate, valid, 0)
        dest = OUT + row.to(tl.int64) * (keep + 1)
        tl.store(dest + rank, tl.where(valid, end - BLOCK + 1, -1), rank < keep)
        pos = tl.load(POS + row)
        tl.store(dest + keep, first + row + 1 - (pos + 1) % BLOCK)
    else:
        stride = tl.cdiv(width, COLS) * TOP
        tl.store(OUT + row.to(tl.int64) * stride + tile * TOP + rank, best)


def select_block_starts(q, pooled, ends, positions, block_size, selected):
    """Reuse bounded score and merge tiles across packed queries and batches."""
    from .compressed_block_ranking import _rank_compressed_blocks

    batch, tokens = positions.shape
    pools = pooled.shape[1]
    keep = selected.shape[-1] - 1
    top = triton.next_power_of_2(keep)
    batched_rank = (
        keep == 512
        and 8192 <= pools <= 32768
        and torch.cuda.get_device_capability(q.device) in ((9, 0), (12, 0))
    )
    if batched_rank:
        # At most 64 MiB of scores and 4 MiB of candidate IDs. The score
        # and rank grids each handle up to 1,024 independent queries at once.
        tile = min(tokens, 1024, (16 << 20) // pools)
        shortlist = torch.empty((tile, 2 * keep), device=q.device, dtype=torch.int32)
        samples = 1024
        probe_rank = max(1, (3 * keep * samples + pools) // (2 * pools))
    else:
        tile = min(tokens, max(1, (1 << 20) // pools))
    scratch = torch.empty((tile, pools), device=q.device, dtype=torch.float32)
    # A single sort of more than 8192 packed 64-bit keys can exceed SM120's
    # per-block shared memory. Keep each tile's best TOP, then rank the union.
    # An element excluded locally cannot be in the global top TOP.
    intermediates = []
    width = pools
    while not batched_rank and width > 8192:
        width = triton.cdiv(width, 4096) * top
        intermediates.append(
            torch.empty((tile, width), device=q.device, dtype=torch.int64)
        )
    if q.stride(-1) != 1:
        q = q.contiguous()
    for b in range(batch):
        for first in range(0, tokens, tile):
            stop = min(first + tile, tokens)
            span = slice(first, stop)
            rows = stop - first
            ranked = scratch[:rows]
            block_scores(
                q[b, span],
                pooled[b],
                ends[b],
                positions[b, span],
                first,
                block_size,
                out=ranked,
            )
            if batched_rank:
                _rank_compressed_blocks[(rows,)](
                    ranked,
                    ends[b],
                    positions[b, span],
                    selected[b, span],
                    shortlist,
                    first,
                    pools,
                    block_size,
                    keep,
                    4096,
                    samples,
                    probe_rank,
                    2 * keep,
                    num_warps=8,
                )
                continue
            for i, intermediate in enumerate(intermediates):
                width = ranked.shape[1]
                _rank_starts[(rows, triton.cdiv(width, 4096))](
                    ranked,
                    ends[b],
                    positions[b, span],
                    intermediate,
                    first,
                    pools,
                    width,
                    keep,
                    block_size,
                    4096,
                    top,
                    i == 0,
                    False,
                    num_warps=8,
                )
                ranked = intermediate[:rows]
            width = ranked.shape[1]
            _rank_starts[(rows, 1)](
                ranked,
                ends[b],
                positions[b, span],
                selected[b, span],
                first,
                pools,
                width,
                keep,
                block_size,
                triton.next_power_of_2(width),
                top,
                not intermediates,
                True,
                num_warps=8 if width >= 4096 else 4,
            )
    return selected


@triton.jit
def _compress_packed_keys(
    KEYS,
    POS,
    OUT,
    ENDS,
    START_POS,
    T: tl.constexpr,
    W: tl.constexpr,
    STRIDE_B: tl.constexpr,
    STRIDE_T: tl.constexpr,
    STRIDE_W: tl.constexpr,
    PSB: tl.constexpr,
    PST: tl.constexpr,
    R: tl.constexpr,
    BR: tl.constexpr,
    BW: tl.constexpr,
):
    block = tl.program_id(0)
    batch = tl.program_id(1)
    within = tl.arange(0, BR)
    physical = block.to(tl.int64) * R + within
    valid = (within < R) & (physical < T)
    pos = tl.load(POS + batch * PSB + physical * PST, valid, 0)
    end = tl.max(tl.where(valid & ((pos + 1) % R == 0), physical, -1), axis=0)
    start = tl.maximum(0, end - R + 1)
    # Empty physical tiles keep the same placeholder as the tensor reference.
    # Their negative end excludes them from ranking.
    rows = tl.minimum(start + within, T - 1)
    cols = tl.arange(0, BW)
    keys = tl.load(
        KEYS
        + batch.to(tl.int64) * STRIDE_B
        + rows[:, None] * STRIDE_T
        + cols[None, :] * STRIDE_W,
        (within[:, None] < R) & (cols[None, :] < W),
        0,
    )
    slot = batch.to(tl.int64) * tl.num_programs(0) + block
    tl.store(OUT + slot * W + cols, tl.sum(keys.to(tl.float32), 0) / R, cols < W)
    tl.store(ENDS + slot, end)
    tl.store(START_POS + slot, tl.load(POS + batch * PSB + start * PST))


def compress_packed_keys(keys, positions, ratio):
    batch, length, width = keys.shape
    blocks = triton.cdiv(length, ratio)
    out = keys.new_empty((batch, blocks, width))
    ends = positions.new_empty((batch, blocks), dtype=torch.int64)
    start_pos = torch.empty_like(ends, dtype=positions.dtype)
    if batch and blocks:
        _compress_packed_keys[(blocks, batch)](
            keys,
            positions,
            out,
            ends,
            start_pos,
            length,
            width,
            *keys.stride(),
            *positions.stride(),
            ratio,
            triton.next_power_of_2(ratio),
            triton.next_power_of_2(width),
        )
    return out, ends, start_pos
