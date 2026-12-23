"""Hopper reduction of the eight-key jobs produced by grouped GQA backward."""

from functools import cache

from ._nvrtc import compile_kernel

# Each warp owns 64 features of eight physical keys. Two records supply
# 2 x 8 query heads, exactly the contraction dimension of one BF16 MMA.
_COMMON = r"""
constexpr int Slots = 513, Heads = 16, Width = 256, Groups = 2;
constexpr int Features = 64;

__device__ __forceinline__ unsigned transpose(unsigned x) {
    unsigned y;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}

"""

_PACK = (
    _COMMON
    + r"""
__device__ __forceinline__ uint4 transpose4(uint4 x) {
    return make_uint4(transpose(x.x), transpose(x.y), transpose(x.z), transpose(x.w));
}

// Arrange both operands in MMA order once per query. The reduction can
// then load a whole warp's fragment contiguously for each selected block.
// The packed buffer borrows dQ storage, including its full batch stride.
__global__ void mlops_pack_selected_kv_inputs(
    const unsigned* q, const unsigned* grad, uint4* packed, int first, int tokens
) {
    int row = blockIdx.x, group = blockIdx.y, batch = blockIdx.z;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int head = group * 8 + (lane >> 2);
    int feature = warp * Features + 8 * (lane & 3);
    long long offset = (((1LL * batch * tokens + first + row) * Heads + head)
                        * Width + feature) / 2;
    constexpr int Pitch = Heads * Width / 8;  // uint4s per dQ row
    packed += (1LL * batch * tokens + group * Window + row) * Pitch + warp * 128 + lane;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint4 a = *reinterpret_cast<const uint4*>(q + offset + 16 * i);
        uint4 b = *reinterpret_cast<const uint4*>(grad + offset + 16 * i);
        packed[32 * i] = transpose4(a);
        packed[32 * i + 64] = transpose4(b);
    }
}
"""
)

_REDUCE = (
    _COMMON
    + r"""
__device__ __forceinline__ unsigned operand(unsigned x) {
    return Packed ? x : transpose(x);
}

__device__ __forceinline__ void product(
    float* dst, unsigned a, unsigned b, unsigned c, unsigned d, unsigned x, unsigned y
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(dst[0]), "+f"(dst[1]), "+f"(dst[2]), "+f"(dst[3])
        : "r"(operand(a)), "r"(operand(b)), "r"(operand(c)), "r"(operand(d)),
          "r"(x), "r"(y));
}

struct Record {
    uint4 q[2], grad[2];
    uint2 weights;
};

__device__ __forceinline__ Record read_record(
    const unsigned* q, const unsigned* grad, const unsigned* coeff,
    int member, int first, int group, int feature, int key, int h, bool valid
) {
    // A second slot >= Slots encodes the shift of a single four-key block.
    // The 4096-query window uses all 12 high bits, including bit 31.
    int row = unsigned(member) >> 20, left = (member >> 10) & 1023, right = member & 1023;
    bool paired = right < Slots;
    int col = paired ? key : key - (right - Slots);
    int slot = (paired && key >= 4) ? right : left;
    int w = (((row * Slots + slot) * Groups + group) * 4 + (col & 3)) * 8 + 2 * h;
    Record r;
    r.weights = (valid && (paired || unsigned(col) < 4))
        ? *reinterpret_cast<const uint2*>(coeff + w) : make_uint2(0, 0);

    if (Packed) {
        constexpr int Pitch = Heads * Width / 8;
        const uint4* base = reinterpret_cast<const uint4*>(q)
            + (group * Window + row) * Pitch + (feature / Features) * 128 + key * 4 + h;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            r.q[i] = base[32 * i];
            r.grad[i] = base[32 * i + 64];
        }
        return r;
    }
    // Four lanes read a contiguous strip of 32 features for one head.
    // The in-register transpose below turns that head into the MMA K axis.
    int head = ((first + row) * Heads + group * 8 + key);
    int offset = (head * Width + feature + 8 * h) / 2;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        r.q[i] = *reinterpret_cast<const uint4*>(q + offset + 16 * i);
        r.grad[i] = *reinterpret_cast<const uint4*>(grad + offset + 16 * i);
    }
    return r;
}

__global__ void mlops_selected_gqa_backward_kv(
    const unsigned* q, const unsigned* grad, const unsigned* coeff,
    const int* counts, const int* ends, const int* job_ends, const int* jobs,
    const int* members, float* dk, float* dv, int first, int tokens, int per_job, int keys
) {
    int job = blockIdx.x, group = blockIdx.y, batch = blockIdx.z;
    int bins = (keys + 3) / 4;
    job_ends += 1LL * batch * bins;
    if (job >= job_ends[bins - 1]) return;

    int stride = bins + (Window * Slots + per_job - 1) / per_job;
    int bin = jobs[1LL * batch * stride + job];
    int count = counts[1LL * batch * bins + bin];
    int start = (job - job_ends[bin] + (count + per_job - 1) / per_job) * per_job;
    int begin = ends[1LL * batch * bins + bin] - count + start;
    int n = min(per_job, count - start);
    members += 1LL * batch * Window * Slots + begin;
    coeff += 1LL * batch * Window * Slots * Groups * 4 * 8;
    q += 1LL * batch * tokens * Heads * Width / 2;
    grad += 1LL * batch * tokens * Heads * Width / 2;
    dk += 1LL * batch * keys * Groups * Width;
    dv += 1LL * batch * keys * Groups * Width;

    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int key = lane >> 2, h = lane & 3, feature = warp * Features;
    float x[2][8] = {}, y[2][8] = {};
    #pragma unroll 1
    for (int i = 0; i < n; i += 2) {
        int u = members[i], v = i + 1 < n ? members[i + 1] : u;
        Record a = read_record(q, grad, coeff, u, first, group, feature, key, h, true);
        Record b = read_record(q, grad, coeff, v, first, group, feature, key, h, i+1 < n);
        // Each INT32 holds a probability in its low half and dS in its high half.
        unsigned ds0 = __byte_perm(a.weights.x, a.weights.y, 0x7632);
        unsigned ds1 = __byte_perm(b.weights.x, b.weights.y, 0x7632);
        unsigned p0 = __byte_perm(a.weights.x, a.weights.y, 0x5410);
        unsigned p1 = __byte_perm(b.weights.x, b.weights.y, 0x5410);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            product(x[j], a.q[j].x, a.q[j].y, b.q[j].x, b.q[j].y, ds0, ds1);
            product(x[j]+4, a.q[j].z, a.q[j].w, b.q[j].z, b.q[j].w, ds0, ds1);
            product(y[j], a.grad[j].x, a.grad[j].y, b.grad[j].x, b.grad[j].y, p0, p1);
            product(y[j]+4, a.grad[j].z, a.grad[j].w, b.grad[j].z, b.grad[j].w, p0, p1);
        }
    }

    // All four warps fill contiguous 1 KiB rows. Hand each complete
    // row to the bulk reduction engine instead of issuing scalar atomics.
    __shared__ __align__(128) float tile[2][8][Width];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            int row = 2 * h + (l & 1);
            int col = feature + 32 * j + 8 * (key / 2) + (key & 1) + (l & 6);
            tile[0][row][col] = x[j][l];
            tile[1][row][col] = y[j][l];
        }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int row = 0; row < 8; ++row) {
            if (bin * 4 + row < keys) {
                int addr = ((bin * 4 + row) * Groups + group) * Width;
                unsigned xaddr = __cvta_generic_to_shared(&tile[0][row][0]);
                unsigned yaddr = __cvta_generic_to_shared(&tile[1][row][0]);
                asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 "
                             "[%0], [%1], 1024;" :: "l"(dk + addr), "r"(xaddr) : "memory");
                asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 "
                             "[%0], [%1], 1024;" :: "l"(dv + addr), "r"(yaddr) : "memory");
            }
        }
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
}
"""
)


@cache
def pack_kernel(device, *, window=2048):
    source = f"constexpr int Window = {window};\n" + _PACK
    return compile_kernel(device, source, "mlops_pack_selected_kv_inputs")


@cache
def kv_kernel(device, *, packed=False, window=2048):
    source = (
        f"constexpr bool Packed = {int(packed)};\n"
        f"constexpr int Window = {window};\n" + _REDUCE
    )
    return compile_kernel(device, source, "mlops_selected_gqa_backward_kv")
