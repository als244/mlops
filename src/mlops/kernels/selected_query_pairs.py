"""Build a union of two query selections for a 16-row Hopper product."""

from functools import cache

import torch

# Two arrays per query pair. A union has at most 2 x 513 starts. Store the
# length in the padding after the starts, and align the slot array to 128 B.
PAIR_PITCH = 1056

_QUERY_PAIRS = r"""
__global__ void pair_selected_queries(
    const int* starts, int* pairs, int first, int tokens, int stride, int pitch
) {
    constexpr int Slots = 513, Buckets = 4096, Threads = 256, Missing = 1023;
    __shared__ int left[Buckets], right[Buckets], prefix[32];
    const int lane = threadIdx.x, row = blockIdx.x, b = blockIdx.y;
    const int* src = starts + (1LL * b * tokens + first + 2 * row) * Slots;
    int* keys = pairs + 1LL * b * stride + 2 * row * pitch;
    int* indices = keys + pitch;
    for (int i = lane; i < Buckets; i += Threads) left[i] = right[i] = -1;
    if (lane < 32) prefix[lane] = 0;
    __syncthreads();

    // Pick one candidate from each query per bucket. Both slots must
    // win their buckets and refer to exactly the same physical start.
    int a[3], bkey[3], u[3], v[3];
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int j = it * Threads + lane;
        a[it] = j < Slots ? src[j] : -1;
        bkey[it] = j < Slots ? src[Slots + j] : -1;
        u[it] = (unsigned(a[it]) * 2654435769u) >> 20;
        v[it] = (unsigned(bkey[it]) * 2654435769u) >> 20;
        if (a[it] >= 0) atomicMax(left + u[it], j);
        if (bkey[it] >= 0) atomicMax(right + v[it], j);
    }
    __syncthreads();

    // Keep the first query in order. Pack two 10-bit original slot
    // indices so the query kernel can scatter coefficients for KV.
    unsigned masks[3];
    bool emit[3];
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int j = it * Threads + lane;
        int y = right[u[it]], z = left[v[it]];
        bool shared = a[it] >= 0 && j == left[u[it]] &&
                      y >= 0 && a[it] == src[Slots + y];
        emit[it] = j < Slots && !(bkey[it] >= 0 && j == right[v[it]] &&
                                  z >= 0 && bkey[it] == src[z]);
        if (j < Slots) {
            keys[j] = a[it];
            indices[j] = j | ((shared ? y : Missing) << 10);
        }
        masks[it] = __ballot_sync(0xffffffff, emit[it]);
        if ((lane & 31) == 0) prefix[it * 8 + (lane >> 5)] = __popc(masks[it]);
    }
    __syncthreads();

    // Append every unmatched second-query slot, including duplicates,
    // in its original order. One warp scans the per-warp counts.
    if (lane < 32) {
        int n = prefix[lane], sum = n;
        #pragma unroll
        for (int i = 1; i < 32; i *= 2) {
            int x = __shfl_up_sync(0xffffffff, sum, i);
            if (lane >= i) sum += x;
        }
        prefix[lane] = Slots + sum - n;
        if (lane == 31) keys[2 * Slots] = Slots + sum;
    }
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        if (emit[it]) {
            int j = it * Threads + lane;
            int i = prefix[it * 8 + (lane >> 5)] +
                    __popc(masks[it] & ((1u << (lane & 31)) - 1));
            keys[i] = bkey[it];
            indices[i] = Missing | (j << 10);
        }
    }
}
"""


@cache
def query_pair_kernel(device):
    compile_kernel = getattr(torch.cuda, "_compile_kernel", None)
    if compile_kernel is None:
        return None
    with torch.cuda.device(device):
        return compile_kernel(_QUERY_PAIRS, "pair_selected_queries")
