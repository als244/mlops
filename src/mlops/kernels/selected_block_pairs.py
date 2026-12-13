"""Find adjacent four-key blocks that can share one eight-key KV product."""

from functools import cache

import torch

# One CUDA block owns a query. Each hash bucket holds *one* candidate per
# half, so repeated starts or collisions can only reduce pairing. The two
# winners must agree on the exact starts before either can claim the other.
_PAIR_AND_COUNT = r"""
__global__ void pair_selected_blocks(
    const int* starts, int* counts, int* pairs,
    int first, int tokens, int bins, int window
) {
    constexpr int Slots = 513;
    constexpr int Threads = 256;
    constexpr int Buckets = 4096;
    __shared__ int winners[2 * Buckets];
    const int row = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    const int* s = starts + (1LL * b * tokens + first + row) * Slots;
    int* out = pairs + (1LL * b * window + row) * Slots;

    #pragma unroll
    for (int i = lane; i < 2 * Buckets; i += Threads) winners[i] = -1;
    __syncthreads();

    int start[3], index[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int j = lane + Threads * i;
        int k = j < Slots ? s[j] : -1;
        start[i] = k <= first + row ? k : -1;
        unsigned bucket = ((unsigned(k) >> 3) * 2654435769u) >> 20;
        index[i] = 2 * bucket + ((unsigned(k) >> 2) & 1);
        if (start[i] >= 0 && !(k & 3)) atomicMax(winners + index[i], j);
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int j = lane + Threads * i;
        if (j >= Slots) break;
        int k = start[i];
        // Negative skips the record. A second slot below Slots is a pair.
        // All other records retain their original intra-bin shift.
        int other = k < 0 ? -1 : Slots + (k & 3);
        if (k >= 0 && !(k & 3) && winners[index[i]] == j) {
            int candidate = winners[index[i] ^ 1];
            if (candidate >= 0 && s[candidate] == (k ^ 4))
                other = (k & 4) ? -1 : candidate;
        }
        out[j] = other;
        if (other >= 0) atomicAdd(counts + 1LL * b * bins + (k >> 2), 1);
    }
}
"""


@cache
def pair_kernel(device):
    """Compile on the input device. Older Torch builds retain the unpaired path."""
    compile_kernel = getattr(torch.cuda, "_compile_kernel", None)
    if compile_kernel is None:
        return None
    with torch.cuda.device(device):
        return compile_kernel(_PAIR_AND_COUNT, "pair_selected_blocks")
