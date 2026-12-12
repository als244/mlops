"""Selected-block GQA backward with local reductions over queries sharing a key block."""

import torch
import triton
import triton.language as tl


@triton.jit
def _selected_gqa_backward_queries(
    Q,
    K,
    V,
    STARTS,
    OUT,
    LSE,
    GRAD,
    DQ,
    COEFF,
    first,
    T: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
    WINDOW: tl.constexpr,
    KEY_TILE: tl.constexpr,
):
    local = tl.program_id(0)
    token = first + local
    group = tl.program_id(1)
    batch = tl.program_id(2).to(tl.int64)
    ratio: tl.constexpr = H // G
    head = tl.arange(0, 16)
    feature = tl.arange(0, D)
    key_lane = tl.arange(0, KEY_TILE)
    active = head < ratio
    q_row = (batch * T + token) * H + group * ratio + head
    q_offset = q_row[:, None] * D + feature[None, :]
    q = tl.load(Q + q_offset, active[:, None], 0)
    grad = tl.load(GRAD + q_offset, active[:, None], 0)
    out = tl.load(OUT + q_offset, active[:, None], 0)
    delta = tl.sum(grad.to(tl.float32) * out.to(tl.float32), 1)
    lse = tl.load(LSE + q_row, active, float("inf"))
    dq = tl.zeros((16, D), tl.float32)
    starts = STARTS + (batch * T + token) * COUNT
    for tile in range(tl.cdiv(COUNT * BLOCK, KEY_TILE)):
        column = tile * KEY_TILE + key_lane
        start = tl.load(starts + column // BLOCK, column < COUNT * BLOCK, -1)
        row = start + column % BLOCK
        valid = (start >= 0) & (start <= token) & (row <= token)
        kv_offset = (((batch * T + row) * G + group) * D)[:, None] + feature[None, :]
        k = tl.load(K + kv_offset, valid[:, None], 0)
        v = tl.load(V + kv_offset, valid[:, None], 0)
        score = tl.dot(q, tl.trans(k)) * (D**-0.5)
        p = tl.where(
            active[:, None] & valid[None, :], tl.exp(score - lse[:, None]), 0.0
        )
        dp = tl.dot(grad, tl.trans(v))
        ds = (p * (dp - delta[:, None]) * (D**-0.5)).to(q.dtype)
        dq += tl.dot(ds, k)
        # The two KV GEMMs need the same rounded operands as the query GEMM.
        # Pack both 16-bit values in one coalesced store for the KV pass.
        slot = ((batch * WINDOW + local) * COUNT + column // BLOCK) * G + group
        offset = ((slot * BLOCK + column % BLOCK) * ratio)[None, :] + head[:, None]
        ds_bits = ds.to(tl.uint16, bitcast=True).to(tl.uint32)
        p_bits = p.to(q.dtype).to(tl.uint16, bitcast=True).to(tl.uint32)
        tl.store(
            COEFF + offset,
            (ds_bits << 16) | p_bits,
            active[:, None] & (column[None, :] < COUNT * BLOCK),
        )
    tl.store(DQ + q_offset, dq, active[:, None])


@triton.jit
def _selected_gqa_backward_group_starts(
    STARTS,
    COUNTS,
    ENDS,
    CURSOR,
    MEMBERS,
    JOB_ENDS,
    JOBS,
    PER_JOB: tl.constexpr,
    first,
    rows,
    T: tl.constexpr,
    COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
    WINDOW: tl.constexpr,
    SCATTER: tl.constexpr,
    TILE: tl.constexpr,
):
    batch = tl.program_id(1).to(tl.int64)
    slot = tl.program_id(0) * TILE + tl.arange(0, TILE)
    start = tl.load(
        STARTS + (batch * T + first) * COUNT + slot, slot < rows * COUNT, -1
    )
    valid = (start >= 0) & (start <= first + slot // COUNT)
    key_bin = batch * tl.cdiv(T, BLOCK) + tl.maximum(start, 0) // BLOCK
    if SCATTER:
        begin = tl.load(ENDS + key_bin, valid, 0) - tl.load(COUNTS + key_bin, valid, 0)
        offset = tl.atomic_add(CURSOR + key_bin, 1, valid, sem="relaxed")
        if JOBS is not None:
            # The first writer in each group of PER_JOB records its bin.
            # This inverts the prefix sums without another kernel or a
            # per-CTA binary search for each KV head.
            lead = valid & (offset % PER_JOB == 0)
            jobs_end = tl.load(JOB_ENDS + key_bin, lead, 0)
            jobs_count = tl.load(COUNTS + key_bin, lead, 0)
            job = jobs_end - tl.cdiv(jobs_count, PER_JOB) + offset // PER_JOB
            addr = batch * (tl.cdiv(T, BLOCK) + tl.cdiv(WINDOW * COUNT, PER_JOB)) + job
            tl.store(
                JOBS + addr, (key_bin - batch * tl.cdiv(T, BLOCK)).to(tl.int32), lead
            )
        # With packed documents a start can be unaligned within its physical bin.
        member = slot * BLOCK + start % BLOCK
        tl.store(MEMBERS + batch * WINDOW * COUNT + begin + offset, member, valid)
    else:
        tl.atomic_add(COUNTS + key_bin, 1, valid, sem="relaxed")


@triton.jit
def _selected_gqa_backward_kv(
    Q,
    GRAD,
    COEFF,
    COUNTS,
    ENDS,
    JOB_ENDS,
    JOBS,
    MEMBERS,
    DK,
    DV,
    first,
    T: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
    WINDOW: tl.constexpr,
    QUERIES: tl.constexpr,
    PER_JOB: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    job = tl.program_id(0)
    group = tl.program_id(1)
    batch = tl.program_id(2).to(tl.int64)
    bins: tl.constexpr = tl.cdiv(T, BLOCK)
    ratio: tl.constexpr = H // G
    ends = JOB_ENDS + batch * bins
    # The final prefix sum lives on device. Use a shape-only launch bound.
    if job < tl.load(ends + bins - 1):
        if JOBS is not None:
            addr = batch * (bins + tl.cdiv(WINDOW * COUNT, PER_JOB)) + job
            key_bin = tl.load(JOBS + addr)
        else:
            # An archived graph has no allocation for the direct job map.
            lo, hi = 0, bins - 1
            for _ in tl.static_range(SEARCH_STEPS):
                mid = (lo + hi) // 2
                right = tl.load(ends + mid) <= job
                lo, hi = tl.where(right, mid + 1, lo), tl.where(right, hi, mid)
            key_bin = lo
        count = tl.load(COUNTS + batch * bins + key_bin)
        begin = tl.load(ENDS + batch * bins + key_bin) - count
        first_job = tl.load(ends + key_bin) - tl.cdiv(count, PER_JOB)
        first_member = (job - first_job) * PER_JOB
        head = tl.arange(0, QUERIES * ratio)
        # Four-key blocks cover at most seven physical keys after shifting.
        # Put that axis on the eight-wide N side of the tensor-core product.
        key = tl.arange(0, 8)
        feature = tl.arange(0, D)
        dk = tl.zeros((D, 8), tl.float32)
        dv = tl.zeros((D, 8), tl.float32)
        for tile in range(tl.cdiv(tl.minimum(PER_JOB, count - first_member), QUERIES)):
            member = first_member + tile * QUERIES + head // ratio
            valid = member < count
            record = tl.load(
                MEMBERS + batch * WINDOW * COUNT + begin + member, valid, 0
            )
            slot = record // BLOCK
            row = (batch * T + first + slot // COUNT) * H + group * ratio + head % ratio
            offset = row[:, None] * D + feature[None, :]
            q = tl.load(Q + offset, valid[:, None], 0)
            grad = tl.load(GRAD + offset, valid[:, None], 0)
            lane = key[:, None] - (record % BLOCK)[None, :]
            base = ((batch * WINDOW * COUNT + slot) * G + group) * BLOCK * ratio
            packed = tl.load(
                COEFF + (base + head % ratio)[None, :] + lane * ratio,
                valid[None, :] & (lane >= 0) & (lane < BLOCK),
                0,
            ).to(tl.uint32)
            ds = (packed >> 16).to(tl.uint16).to(q.dtype, bitcast=True)
            p = packed.to(tl.uint16).to(q.dtype, bitcast=True)
            dk += tl.dot(tl.trans(q), tl.trans(ds))
            dv += tl.dot(tl.trans(grad), tl.trans(p))
        row = key_bin * BLOCK + key
        # Shifted starts from this bin cover at most 2 * BLOCK - 1 physical keys.
        valid = (key < 2 * BLOCK - 1) & (row < T)
        offset = (((batch * T + row) * G + group) * D)[:, None] + feature[None, :]
        tl.atomic_add(DK + offset, tl.trans(dk), valid[:, None], sem="relaxed")
        tl.atomic_add(DV + offset, tl.trans(dv), valid[:, None], sem="relaxed")


def grouped_backward(q, k, v, starts, out, lse, grad, block_size, *, direct_jobs=True):
    """Compute dQ by query and reduce dK/dV over at most 64 selected blocks per job."""
    if block_size != 4:
        raise ValueError("grouped KV reduction requires four-key blocks")
    batch, tokens, heads, width = q.shape
    groups = k.shape[2]
    count = starts.shape[-1]
    window = min(tokens, 2048)
    bins = triton.cdiv(tokens, block_size)
    per_job = 64
    dq = torch.empty_like(q)
    dk = torch.zeros_like(k, dtype=torch.float32)
    dv = torch.zeros_like(dk)
    coeff = torch.empty(
        (batch, window, count, groups, block_size, heads // groups),
        device=q.device,
        dtype=torch.int32,
    )
    members = torch.empty((batch, window, count), device=q.device, dtype=torch.int32)
    counts = torch.empty((batch, bins), device=q.device, dtype=torch.int32)
    cursor = torch.empty_like(counts)
    # At most one partially filled job per bin, plus the full jobs.
    jobs = None
    if direct_jobs:
        jobs = torch.empty(
            (batch, bins + triton.cdiv(window * count, per_job)),
            dtype=torch.int32,
            device=q.device,
        )
    for first in range(0, tokens, window):
        rows = min(window, tokens - first)
        grid = (triton.cdiv(rows * count, 256), batch)
        counts.zero_()
        cursor.zero_()
        _selected_gqa_backward_queries[(rows, groups, batch)](
            q,
            k,
            v,
            starts,
            out,
            lse,
            grad,
            dq,
            coeff,
            first,
            tokens,
            heads,
            groups,
            width,
            count,
            block_size,
            window,
            32,
            num_warps=4,
        )
        _selected_gqa_backward_group_starts[grid](
            starts,
            counts,
            None,
            None,
            None,
            None,
            None,
            per_job,
            first,
            rows,
            tokens,
            count,
            block_size,
            window,
            False,
            256,
        )
        ends = counts.cumsum(1, dtype=torch.int32)
        job_ends = ((counts + per_job - 1) // per_job).cumsum(1, dtype=torch.int32)
        _selected_gqa_backward_group_starts[grid](
            starts,
            counts,
            ends,
            cursor,
            members,
            job_ends,
            jobs,
            per_job,
            first,
            rows,
            tokens,
            count,
            block_size,
            window,
            True,
            256,
        )
        max_jobs = min(rows * count, bins) + triton.cdiv(rows * count, per_job)
        _selected_gqa_backward_kv[(max_jobs, groups, batch)](
            q,
            grad,
            coeff,
            counts,
            ends,
            job_ends,
            jobs,
            members,
            dk,
            dv,
            first,
            tokens,
            heads,
            groups,
            width,
            count,
            block_size,
            window,
            4,
            per_job,
            (bins - 1).bit_length(),
            num_warps=4,
            num_stages=1,
        )
    return dq, dk.to(k.dtype), dv.to(v.dtype)
