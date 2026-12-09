"""Exact row-wise selection for long compressed-block score rows."""

import triton
import triton.language as tl


@triton.jit
def _radix_cutoff(scores, pools: tl.constexpr, keep: tl.constexpr, width: tl.constexpr):
    """Find the kth score and the number of its earliest ties to include."""
    cols = tl.arange(0, width)
    bins = tl.arange(0, 256)
    prefix = tl.full((), 0, tl.uint32)
    mask = tl.full((), 0, tl.uint32)
    remaining = tl.full((), keep, tl.int32)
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
):
    """Publish the exact score-ordered starts and causal tail for one query."""
    row = tl.program_id(0)
    scores = SCORES + row.to(tl.int64) * POOLS
    candidates = SHORTLIST + row.to(tl.int64) * CAPACITY
    out = OUT + row.to(tl.int64) * (KEEP + 1)
    minimum: tl.constexpr = -9223372036854775807 - 1

    # Probe uniformly spaced columns for a threshold. The sample affects how
    # much work follows. The full-row count proves whether the shortlist contains
    # every winner. A physical-column tie breaker makes the threshold unique.
    sample_col = (tl.arange(0, SAMPLES) * POOLS + POOLS // 2) // SAMPLES
    values = tl.load(scores + sample_col).to(tl.int32, bitcast=True)
    keys = (values.to(tl.int64) << 32) | (POOLS - 1 - sample_col).to(tl.int64)
    probe_width: tl.constexpr = triton.next_power_of_2(PROBE_RANK)
    sample_top = tl.topk(keys, probe_width)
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

    # A masked (-inf) pivot means all nonnegative scores were considered,
    # including rows with fewer than KEEP visible blocks.
    if (count <= CAPACITY) & ((count >= KEEP) | (pivot_bits < 0)):
        available = count
    else:
        cutoff, ties_left = _radix_cutoff(scores, POOLS, KEEP, WIDTH)
        tl.debug_barrier()
        written = tl.full((), 0, tl.int32)
        for tile in range(tl.cdiv(POOLS, WIDTH)):
            col = tile * WIDTH + lane
            value = tl.load(scores + col, col < POOLS, -float("inf"))
            key = value.to(tl.uint32, bitcast=True) ^ 0x80000000
            tied = (key == cutoff) & (col < POOLS)
            include = (col < POOLS) & (
                (key > cutoff) | (tied & (tl.cumsum(tied.to(tl.int32), 0) <= ties_left))
            )
            slot = written + tl.cumsum(include.to(tl.int32), 0) - 1
            tl.store(candidates + slot, col, include)
            written += tl.sum(include.to(tl.int32), 0)
            ties_left -= tl.sum(tied.to(tl.int32), 0)
        available = KEEP

    tl.debug_barrier()
    slot = tl.arange(0, CAPACITY)
    col = tl.load(candidates + slot, slot < available, 0)
    bits = tl.load(scores + col, slot < available, -float("inf")).to(
        tl.int32, bitcast=True
    )
    keys = (bits.to(tl.int64) << 32) | (POOLS - 1 - col).to(tl.int64)
    winners = tl.topk(tl.where(slot < available, keys, minimum), KEEP)
    col = POOLS - 1 - (winners & 0xFFFFFFFF).to(tl.int32)
    valid = (winners >= 0) & ((winners >> 32) < 0x7F800000)
    end = tl.load(ENDS + col, valid, 0)
    tl.store(out + tl.arange(0, KEEP), tl.where(valid, end - BLOCK + 1, -1))
    position = tl.load(POSITIONS + row)
    tl.store(out + KEEP, first + row + 1 - (position + 1) % BLOCK)
