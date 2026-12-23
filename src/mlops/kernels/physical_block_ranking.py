"""Exact top-512 ranking for four-key physical groups in long packed sequences.

The score histogram sets a conservative lower bound, never an estimate of
the final answer. A row with many ties may exceed the shared shortlist. Only
those rows need the full radix selection on (score, inverse physical index).
"""

import os
import shutil
from functools import cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from ._nvrtc import compile_kernel

_RANK = r"""
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

using Key = unsigned long long;
constexpr int Threads = 256;
constexpr int Keep = 512;
constexpr int Capacity = 4 * Threads;

struct Maximum {
    __device__ unsigned operator()(unsigned a, unsigned b) const {
        return a > b ? a : b;
    }
};

// Scores are nonnegative float32. Invalid entries have a zero key and a
// valid score of zero still has a nonzero key. Earlier columns win ties.
__device__ __forceinline__ Key key(unsigned bits, unsigned column) {
    return bits >= 0x7f800000u ? 0ull : (Key(bits) << 32) | ~column;
}

__global__ void rank_physical_blocks(
    const float* __restrict__ scores, const long long* ends,
    const long long* positions, int* selected, int first, int width
) {
    using Sort = cub::BlockRadixSort<Key, Threads, 4>;
    using Reduce = cub::BlockReduce<unsigned, Threads>;
    using Scan = cub::BlockScan<int, Threads>;
    __shared__ union {
        typename Sort::TempStorage sort;
        typename Reduce::TempStorage maximum;
        typename Scan::TempStorage scan;
    } temp;
    __shared__ int hist[Threads], base, cutoff, size, remaining, total;
    __shared__ Key candidates[Capacity], threshold;
    const int t = threadIdx.x, row = blockIdx.x, query = first + row;
    const int end = min(width, query / 4 + 1);
    const int begin = min(end - 1, max(0, (query - int(positions[row])) / 4));
    const float* values = scores + row * width;

    // Sample only to center the histogram. Count the entire causal range,
    // including both overflow buckets, so missed outliers cannot affect top-k.
    unsigned sample = __float_as_uint(values[begin + (end - begin) * t / Threads]);
    unsigned peak = Reduce(temp.maximum).Reduce(
        sample < 0x7f800000u ? sample : 0, Maximum());
    if (t == 0) base = int(peak >> 17) - 192;
    hist[t] = 0;
    __syncthreads();
    for (int j = begin + t; j < end; j += Threads) {
        unsigned bits = __float_as_uint(values[j]);
        if (bits < 0x7f800000u)
            atomicAdd(hist + min(255, max(0, int(bits >> 17) - base)), 1);
    }
    __syncthreads();
    int count = hist[255 - t], sum;
    Scan(temp.scan).InclusiveSum(count, sum);
    if (sum >= Keep && sum - count < Keep) {
        cutoff = 255 - t;
        size = sum;
    }
    if (t == 255) total = sum;
    __syncthreads();
    if (t == 0) {
        if (total < Keep) {
            size = total;
            cutoff = 0;
        }
        threshold = cutoff > 0 ? Key(cutoff + base) << 49 : 1ull;
        remaining = Keep;
    }
    __syncthreads();

    // Too many candidates at the cutoff. Refine one byte at a time until
    // we know the exact key of the last winner, including ties on score.
    if (size > Capacity) {
        if (t == 0) threshold = 0;
        __syncthreads();
        for (int shift = 56; shift >= 0; shift -= 8) {
            const Key prefix = threshold;
            const int needed = remaining;
            hist[t] = 0;
            __syncthreads();
            for (int j = begin + t; j < end; j += Threads) {
                Key k = key(__float_as_uint(values[j]), j);
                if ((k & ~(~0ull >> (56 - shift))) == prefix)
                    atomicAdd(hist + ((k >> shift) & 255), 1);
            }
            __syncthreads();
            int n = hist[255 - t], before;
            Scan(temp.scan).ExclusiveSum(n, before);
            if (before < needed && before + n >= needed) {
                remaining = needed - before;
                threshold = prefix | (Key(255 - t) << shift);
            }
            __syncthreads();
        }
    }
    __syncthreads();
    if (t == 0) size = 0;
    __syncthreads();
    const Key limit = threshold > 0 ? threshold : 1ull;
    for (int j = begin + t; j < end; j += Threads) {
        Key k = key(__float_as_uint(values[j]), j);
        if (k >= limit) {
            int slot = atomicAdd(&size, 1);
            if (slot < Capacity) candidates[slot] = k;
        }
    }
    __syncthreads();
    Key local[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int index = i * Threads + t;
        local[i] = index < size ? candidates[index] : 0ull;
    }
    Sort(temp.sort).SortDescendingBlockedToStriped(local);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        selected[row * (Keep + 1) + i * Threads + t] =
            local[i] ? int(ends[~unsigned(local[i])]) - 3 : -1;
    }
    if (t == 0)
        selected[row * (Keep + 1) + Keep] = query + 1 - (positions[row] + 1) % 4;
}
"""


@cache
def rank_kernel(device):
    """Load one NVRTC module per CUDA device when the toolkit supplies CUB."""
    roots = [Path(os.environ[k]) for k in ("CUDA_HOME", "CUDA_PATH") if k in os.environ]
    if nvcc := shutil.which("nvcc"):
        roots.append(Path(nvcc).resolve().parents[1])
    roots.append(Path("/usr/local/cuda"))
    for root in roots:
        include = root / "include"
        for headers in (include / "cccl", include):
            if (headers / "cub/block/block_radix_sort.cuh").is_file():
                return compile_kernel(
                    device,
                    _RANK,
                    "rank_physical_blocks",
                    cuda_include_dirs=[str(headers), str(include)],
                    nvcc_options=["--std=c++17"],
                )
    return None


@triton.jit
def _score_physical_blocks(
    Q,
    K,
    ENDS,
    POS,
    OUT,
    first,
    width,
    SQ: tl.constexpr,
    SH: tl.constexpr,
):
    row = tl.program_id(0) * 64 + tl.arange(0, 64)
    column = tl.program_id(1) * 128 + tl.arange(0, 128)
    feature = tl.arange(0, 128)
    keys = tl.load(K + column[None, :] * 128 + feature[:, None])
    scores = tl.zeros((64, 128), dtype=tl.float32)
    # Reuse each key tile across the four heads without materializing head
    # scores. Preserve the original FP32 order of the four rectified dots.
    for h in tl.static_range(4):
        q = tl.load(Q + row[:, None] * SQ + h * SH + feature[None, :])
        scores += tl.maximum(tl.dot(q, keys), 0.0)
    end = tl.load(ENDS + column).to(tl.int32)
    pos = tl.load(POS + row).to(tl.int32)
    valid = (end[None, :] <= first + row[:, None]) & (
        end[None, :] >= first + row[:, None] - pos[:, None] + 3
    )
    tl.store(
        OUT + row[:, None] * width + column[None, :],
        tl.where(valid, scores, -float("inf")),
    )


def select_physical_blocks(
    q, pooled, ends, positions, block_size, selected, *, origin=0, wide_scores=False
):
    """Try a bounded causal-prefix scorer on complete physical tiles."""
    batch, tokens = positions.shape
    pools = pooled.shape[1]
    if not (
        block_size == 4
        and selected.shape[-1] == 513
        and q.shape[2:] == (4, 128)
        and q.dtype == torch.bfloat16
        and q.stride(-1) == 1
        and ends.dtype == positions.dtype == torch.int64
        and origin + tokens <= pools * 4
        and pools % 128 == 0
        and tokens >= 8192
        and pools * 4 <= 1 << 20
        and tokens % 1024 == 0
    ):
        return False
    rank = rank_kernel(q.device)
    if rank is None:
        return False

    # A tile of 1024 queries fits in 256 MiB through 256K. Smaller L2
    # caches favor 512 queries at that length. Bound scratch for longer runs.
    cap = 128
    if torch.cuda.get_device_capability(q.device) == (9, 0):
        # Ranking has one CTA per query. Give a sharded 1M bank at least
        # 512 independent rows per launch. Keep the unsharded allocation.
        cap = 512 if wide_scores else 256
    tile = 1024
    while tile * pools * 4 > cap << 20:
        tile //= 2
    scratch = torch.empty(tile * pools, device=q.device, dtype=torch.float32)
    for b in range(batch):
        for first in range(0, tokens, tile):
            span = slice(first, first + tile)
            # The last visible end cannot be in a later physical group.
            # Only the last tile of keys can contain future or empty groups.
            width = triton.cdiv(origin + first + tile, 4 * 128) * 128
            scores = scratch[: tile * width].view(tile, width)
            _score_physical_blocks[(tile // 64, width // 128)](
                q[b, span],
                pooled[b],
                ends[b],
                positions[b, span],
                scores,
                first + origin,
                width,
                q.stride(1),
                q.stride(2),
                num_warps=4,
            )
            rank(
                grid=(tile, 1, 1),
                block=(256, 1, 1),
                args=[
                    scores,
                    ends[b],
                    positions[b, span],
                    selected[b, span],
                    first + origin,
                    width,
                ],
            )
    return True
