"""Exact batched selection of scored physical blocks for packed attention."""

import triton
import triton.language as tl


@triton.jit
def _radix_cutoff(scores, pools: tl.constexpr, rank, width: tl.constexpr):
    """Find the kth score and the number of its earliest ties to include."""
    cols = tl.arange(0, width)
    bins = tl.arange(0, 256)
    prefix = tl.full((), 0, tl.uint32)
    mask = tl.full((), 0, tl.uint32)
    remaining = tl.full((), 0, tl.int32) + rank
    for digit in tl.static_range(4):
        shift = (3 - digit) * 8
        histogram = tl.full((256,), 0, tl.int32)
        for tile in range(tl.cdiv(pools, width)):
            col = tile * width + cols
            value = tl.load(scores + col, col < pools, -float("inf"))
            key = value.to(tl.uint32, bitcast=True) ^ 0x80000000
            byte = ((key >> shift) & 255).to(tl.int32)
            histogram += tl.histogram(
                byte, 256, mask=(col < pools) & ((key & mask) == prefix)
            )
        above_or_equal = tl.cumsum(histogram, 0, reverse=True)
        cutoff = tl.max(tl.where(above_or_equal >= remaining, bins, 0), 0)
        remaining -= tl.sum(tl.where(bins > cutoff, histogram, 0), 0)
        prefix |= cutoff.to(tl.uint32) << shift
        mask |= tl.full((), 255, tl.uint32) << shift
    return prefix, remaining


@triton.jit
def _top_keys(keys, size: tl.constexpr):
    if size == 1:
        return tl.expand_dims(tl.max(keys, 0), 0)
    else:
        return tl.topk(keys, size)


@triton.jit
def _sample_candidates(
    scores,
    candidates,
    POOLS: tl.constexpr,
    WIDTH: tl.constexpr,
    SAMPLES: tl.constexpr,
    PROBE_RANK: tl.constexpr,
    CAPACITY: tl.constexpr,
):
    minimum: tl.constexpr = -9223372036854775807 - 1
    # Probe uniformly spaced columns for a threshold. The sample affects how
    # much work follows. The full-row count proves whether the shortlist contains
    # every winner. A physical-column tie breaker makes the threshold unique.
    sample = tl.arange(0, SAMPLES)
    if POOLS * SAMPLES > 0x7FFFFFFF:
        sample_col = ((sample.to(tl.int64) * POOLS + POOLS // 2) // SAMPLES).to(
            tl.int32
        )
    else:
        sample_col = (sample * POOLS + POOLS // 2) // SAMPLES
    values = tl.load(scores + sample_col).to(tl.int32, bitcast=True)
    keys = (values.to(tl.int64) << 32) | (POOLS - 1 - sample_col).to(tl.int64)
    probe_width: tl.constexpr = triton.next_power_of_2(PROBE_RANK)
    sample_top = _top_keys(keys, probe_width)
    pivot = tl.max(
        tl.where(tl.arange(0, probe_width) == PROBE_RANK - 1, sample_top, minimum), 0
    )
    pivot_bits = (pivot >> 32).to(tl.int32)
    pivot_col = POOLS - 1 - (pivot & 0xFFFFFFFF).to(tl.int32)

    lane = tl.arange(0, WIDTH)
    count = tl.full((), 0, tl.int32)
    for tile in range(tl.cdiv(POOLS, WIDTH)):
        col = tile * WIDTH + lane
        value = tl.load(scores + col, col < POOLS, -float("inf"))
        bits = value.to(tl.int32, bitcast=True)
        include = (
            (col < POOLS)
            & (bits >= 0)
            & ((bits > pivot_bits) | ((bits == pivot_bits) & (col <= pivot_col)))
        )
        slot = count + tl.cumsum(include.to(tl.int32), 0) - 1
        tl.store(candidates + slot, col, include & (slot < CAPACITY))
        count += tl.sum(include.to(tl.int32), 0)

    return count, pivot_bits


@triton.jit
def _collect_rank_range(
    scores,
    candidates,
    first_rank,
    stop_rank,
    POOLS: tl.constexpr,
    WIDTH: tl.constexpr,
    SKIP: tl.constexpr,
):
    """Collect exactly the physical columns in [first_rank, stop_rank)."""
    low, low_ties = _radix_cutoff(scores, POOLS, stop_rank, WIDTH)
    if SKIP:
        high, high_ties = _radix_cutoff(scores, POOLS, first_rank, WIDTH)
    written = tl.full((), 0, tl.int32)
    lane = tl.arange(0, WIDTH)
    for tile in range(tl.cdiv(POOLS, WIDTH)):
        col = tile * WIDTH + lane
        value = tl.load(scores + col, col < POOLS, -float("inf"))
        key = value.to(tl.uint32, bitcast=True) ^ 0x80000000
        tied = (key == low) & (col < POOLS)
        include = (col < POOLS) & (
            (key > low) | (tied & (tl.cumsum(tied.to(tl.int32), 0) <= low_ties))
        )
        low_ties -= tl.sum(tied.to(tl.int32), 0)
        if SKIP:
            tied = (key == high) & (col < POOLS)
            include &= (key < high) | (
                tied & (tl.cumsum(tied.to(tl.int32), 0) > high_ties)
            )
            high_ties -= tl.sum(tied.to(tl.int32), 0)
        slot = written + tl.cumsum(include.to(tl.int32), 0) - 1
        tl.store(candidates + slot, col, include)
        written += tl.sum(include.to(tl.int32), 0)


@triton.jit
def _rank_compressed_blocks(
    SCORES,
    ENDS,
    POSITIONS,
    OUT,
    SHORTLIST,
    first,
    POOLS: tl.constexpr,
    BLOCK: tl.constexpr,
    KEEP: tl.constexpr,
    WIDTH: tl.constexpr,
    SAMPLES: tl.constexpr,
    PROBE_RANK: tl.constexpr,
    CAPACITY: tl.constexpr,
    RANK_TILE: tl.constexpr,
):
    """Order one query's selected starts, splitting wide results across CTAs."""
    bands: tl.constexpr = tl.cdiv(KEEP, RANK_TILE)
    row = tl.program_id(0) // bands
    band = tl.program_id(0) % bands
    scores = SCORES + row.to(tl.int64) * POOLS
    out = OUT + row.to(tl.int64) * (KEEP + 1)
    minimum: tl.constexpr = -9223372036854775807 - 1
    if POOLS <= WIDTH and KEEP <= RANK_TILE:
        col = tl.arange(0, WIDTH)
        valid = col < POOLS
        begin = 0
    else:
        if KEEP <= RANK_TILE:
            begin = 0
            candidates = SHORTLIST + row.to(tl.int64) * CAPACITY
            count, pivot = _sample_candidates(
                scores, candidates, POOLS, WIDTH, SAMPLES, PROBE_RANK, CAPACITY
            )
            # A masked pivot includes every visible score. Otherwise the full-row
            # count certifies that the shortlist contains every requested rank.
            if (count <= CAPACITY) & ((count >= KEEP) | (pivot < 0)):
                available = count
            else:
                tl.debug_barrier()
                _collect_rank_range(scores, candidates, 0, KEEP, POOLS, WIDTH, False)
                available = KEEP
            slot = tl.arange(0, CAPACITY)
        else:
            # A wide result is its own scratch. Each CTA owns disjoint output
            # ranks, including when an equal-score run crosses their boundary.
            begin = band * RANK_TILE
            stop = tl.minimum(begin + RANK_TILE, KEEP)
            candidates = out + begin
            if begin == 0:
                _collect_rank_range(scores, candidates, 0, stop, POOLS, WIDTH, False)
            else:
                _collect_rank_range(scores, candidates, begin, stop, POOLS, WIDTH, True)
            available = stop - begin
            slot = tl.arange(0, RANK_TILE)
        tl.debug_barrier()
        valid = slot < available
        col = tl.load(candidates + slot, valid, 0)
    bits = tl.load(scores + col, valid, -float("inf")).to(tl.int32, bitcast=True)
    keys = (bits.to(tl.int64) << 32) | (POOLS - 1 - col).to(tl.int64)
    winners = _top_keys(tl.where(valid, keys, minimum), RANK_TILE)
    col = POOLS - 1 - (winners & 0xFFFFFFFF).to(tl.int32)
    valid = (winners >= 0) & ((winners >> 32) < 0x7F800000)
    end = tl.load(ENDS + col, valid, 0)
    if KEEP > RANK_TILE:
        tl.debug_barrier()
    rank = begin + tl.arange(0, RANK_TILE)
    tl.store(out + rank, tl.where(valid, end - BLOCK + 1, -1), rank < KEEP)
    if band == 0:
        position = tl.load(POSITIONS + row)
        tl.store(out + KEEP, first + row + 1 - (position + 1) % BLOCK)
