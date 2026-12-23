"""Selected-block GQA backward with local reductions over queries sharing a key block."""

import torch
import triton
import triton.language as tl

_HOPPER = (9, 0)


@triton.jit
def _order_selected_keys(STARTS, ORDERED, first, T: tl.constexpr, COUNT: tl.constexpr):
    # Only the backward traversal changes. Keep the public score order and
    # duplicates intact. Pad below even the -1 sentinel.
    row = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    slot = tl.arange(0, 1024)
    src = (batch * T + first + row) * COUNT
    dst = (batch * tl.num_programs(0) + row) * COUNT
    keys = tl.load(STARTS + src + slot, slot < COUNT, -2147483648)
    tl.store(ORDERED + dst + slot, tl.sort(keys, descending=True), slot < COUNT)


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
    origin,
    first,
    KEYS: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
    WINDOW: tl.constexpr,
    KEY_TILE: tl.constexpr,
    NARROW: tl.constexpr,
    PAIR_PITCH: tl.constexpr = 0,
):
    local = tl.program_id(0)
    token = first + local * (2 if PAIR_PITCH else 1)
    group = tl.program_id(1)
    batch = tl.program_id(2).to(tl.int64)
    ratio: tl.constexpr = H // G
    # A single query can transpose its products to use just eight heads.
    # Two adjacent queries can fill a 16-row tile without padding.
    head = tl.arange(0, 8 if NARROW else 16)
    feature = tl.arange(0, D)
    key_lane = tl.arange(0, KEY_TILE)
    if PAIR_PITCH:
        # Lanes 0..7 and 8..15 see the same physical key tile but have
        # independent selection membership, causal limits and normalizers.
        # Only the batch bases need 64-bit offsets in this specialization.
        Q += batch * T * H * D
        OUT += batch * T * H * D
        GRAD += batch * T * H * D
        LSE += batch * T * H
        DQ += batch * T * H * D
        K += batch * KEYS * G * D
        V += batch * KEYS * G * D
        COEFF += batch * WINDOW * COUNT * BLOCK * H
        side = head // ratio
        active = head < 2 * ratio
        q_row = (token + side) * H + group * ratio + head % ratio
    else:
        active = head < ratio
        q_row = (batch * T + token) * H + group * ratio + head
    q_offset = q_row[:, None] * D + feature[None, :]
    q = tl.load(Q + q_offset, active[:, None], 0)
    grad = tl.load(GRAD + q_offset, active[:, None], 0)
    out = tl.load(OUT + q_offset, active[:, None], 0)
    delta = tl.sum(grad.to(tl.float32) * out.to(tl.float32), 1)
    lse = tl.load(LSE + q_row, active, float("inf"))
    if NARROW:
        dq = tl.zeros((D, 8), tl.float32)
    else:
        dq = tl.zeros((16, D), tl.float32)
    if PAIR_PITCH:
        starts = STARTS + batch * T * (H * D // 2) + local * 2 * PAIR_PITCH
        limit = tl.load(starts + 2 * COUNT) * BLOCK
    else:
        starts = STARTS + (batch * T + token) * COUNT
        limit = COUNT * BLOCK
    for tile in range(tl.cdiv(limit, KEY_TILE)):
        column = tile * KEY_TILE + key_lane
        start = tl.load(starts + column // BLOCK, column < limit, -1)
        row = start + column % BLOCK
        if PAIR_PITCH:
            both = tl.load(
                starts + PAIR_PITCH + column // BLOCK, column < limit, 0xFFFFF
            )
            slot = (both[None, :] >> (side[:, None] * 10)) & 1023
            valid = (
                (start >= 0)
                & (start <= origin + token + 1)
                & (row <= origin + token + 1)
            )
            kv_offset = ((row * G + group) * D)[:, None] + feature[None, :]
        else:
            valid = (start >= 0) & (start <= origin + token) & (row <= origin + token)
            kv_offset = (((batch * KEYS + row) * G + group) * D)[:, None] + feature[
                None, :
            ]
        k = tl.load(K + kv_offset, valid[:, None], 0)
        v = tl.load(V + kv_offset, valid[:, None], 0)
        if NARROW:
            score = tl.trans(tl.dot(k, tl.trans(q))) * (D**-0.5)
        else:
            score = tl.dot(q, tl.trans(k)) * (D**-0.5)
        if PAIR_PITCH:
            live = (
                (slot < COUNT)
                & valid[None, :]
                & (row[None, :] <= (origin + token + side)[:, None])
            )
        else:
            live = active[:, None] & valid[None, :]
        p = tl.where(live, tl.exp(score - lse[:, None]), 0.0)
        if NARROW:
            dp = tl.trans(tl.dot(v, tl.trans(grad)))
        else:
            dp = tl.dot(grad, tl.trans(v))
        ds = (p * (dp - delta[:, None]) * (D**-0.5)).to(q.dtype)
        if NARROW:
            dq += tl.dot(tl.trans(k), tl.trans(ds))
        else:
            dq += tl.dot(ds, k)
        # The two KV GEMMs need the same rounded operands as the query GEMM.
        # Pack both 16-bit values in one coalesced store for the KV pass.
        if PAIR_PITCH:
            entry = ((2 * local + side)[:, None] * COUNT + slot) * G + group
            offset = (entry * BLOCK + (column % BLOCK)[None, :]) * ratio + (
                head % ratio
            )[:, None]
            write = slot < COUNT
        else:
            entry = ((batch * WINDOW + local) * COUNT + column // BLOCK) * G + group
            offset = ((entry * BLOCK + column % BLOCK) * ratio)[None, :] + head[:, None]
            write = active[:, None] & (column[None, :] < COUNT * BLOCK)
        ds_bits = ds.to(tl.uint16, bitcast=True).to(tl.uint32)
        p_bits = p.to(q.dtype).to(tl.uint16, bitcast=True).to(tl.uint32)
        tl.store(
            COEFF + offset,
            (ds_bits << 16) | p_bits,
            write,
        )
    if NARROW:
        tl.store(DQ + q_offset, tl.trans(dq), active[:, None])
    else:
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
    PAIRS,
    PER_JOB: tl.constexpr,
    origin,
    first,
    rows,
    KEYS: tl.constexpr,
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
    valid = (start >= 0) & (start <= origin + first + slot // COUNT)
    key_bin = batch * tl.cdiv(KEYS, BLOCK) + tl.maximum(start, 0) // BLOCK
    if SCATTER:
        if PAIRS is not None:
            other = tl.load(
                PAIRS + batch * WINDOW * COUNT + slot, slot < rows * COUNT, -1
            )
            valid = valid & (other >= 0)
            # Match pair_selected_blocks. An upper singleton uses the
            # preceding bin and lanes 4..7 of its eight-row product.
            if WINDOW == 4096:
                key_bin -= (other == COUNT + BLOCK).to(tl.int32)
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
            addr = (
                batch * (tl.cdiv(KEYS, BLOCK) + tl.cdiv(WINDOW * COUNT, PER_JOB)) + job
            )
            tl.store(
                JOBS + addr, (key_bin - batch * tl.cdiv(KEYS, BLOCK)).to(tl.int32), lead
            )
        # With packed documents a start can be unaligned within its physical bin.
        if PAIRS is not None:
            # 12 bits for a query within a window, 10 each for the two
            # selection slots. A singleton encodes COUNT + shift instead.
            member = ((slot // COUNT) << 20) | ((slot % COUNT) << 10) | other
        else:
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
    KEYS: tl.constexpr,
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
    PAIRED: tl.constexpr,
):
    job = tl.program_id(0)
    group = tl.program_id(1)
    batch = tl.program_id(2).to(tl.int64)
    bins: tl.constexpr = tl.cdiv(KEYS, BLOCK)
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
        # An aligned pair uses the full tile. A shifted singleton uses up to seven keys.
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
            if PAIRED:
                query = record >> 20
                if WINDOW == 4096:
                    query &= 4095
                left = (record >> 10) & 1023
                other = record & 1023
            else:
                slot = record // BLOCK
                query = slot // COUNT
            row = (batch * T + first + query) * H + group * ratio + head % ratio
            offset = row[:, None] * D + feature[None, :]
            q = tl.load(Q + offset, valid[:, None], 0)
            grad = tl.load(GRAD + offset, valid[:, None], 0)
            if PAIRED:
                paired = other < COUNT
                shift = tl.where(paired, 0, other - COUNT)
                lane = key[:, None] - shift[None, :]
                use_right = (key[:, None] >= BLOCK) & paired[None, :]
                index = tl.where(use_right, other[None, :], left[None, :])
                base = ((batch * WINDOW + query) * COUNT * G + group) * BLOCK * ratio
                offset = (
                    (base + head % ratio)[None, :]
                    + index * G * BLOCK * ratio
                    + (lane % BLOCK) * ratio
                )
                live = paired[None, :] | ((lane >= 0) & (lane < BLOCK))
            else:
                lane = key[:, None] - (record % BLOCK)[None, :]
                base = ((batch * WINDOW * COUNT + slot) * G + group) * BLOCK * ratio
                offset = (base + head % ratio)[None, :] + lane * ratio
                live = (lane >= 0) & (lane < BLOCK)
            packed = tl.load(COEFF + offset, valid[None, :] & live, 0).to(tl.uint32)
            ds = (packed >> 16).to(tl.uint16).to(q.dtype, bitcast=True)
            p = packed.to(tl.uint16).to(q.dtype, bitcast=True)
            dk += tl.dot(tl.trans(q), tl.trans(ds))
            dv += tl.dot(tl.trans(grad), tl.trans(p))
        row = key_bin * BLOCK + key
        valid = row < KEYS
        if not PAIRED:
            valid = valid & (key < 2 * BLOCK - 1)
        offset = (((batch * KEYS + row) * G + group) * D)[:, None] + feature[None, :]
        tl.atomic_add(DK + offset, tl.trans(dk), valid[:, None], sem="relaxed")
        tl.atomic_add(DV + offset, tl.trans(dv), valid[:, None], sem="relaxed")


def grouped_backward(
    q,
    k,
    v,
    starts,
    out,
    lse,
    grad,
    block_size,
    *,
    direct_jobs=True,
    origin=0,
    key_ordered=False,
):
    """Compute dQ by query and reduce dK/dV in bounded jobs by physical key."""
    if block_size != 4:
        raise ValueError("grouped KV reduction requires four-key blocks")
    batch, tokens, heads, width = q.shape
    groups = k.shape[2]
    count = starts.shape[-1]
    keys = k.shape[1]
    capability = torch.cuda.get_device_capability(q.device)
    narrow = heads // groups == 8 and capability in ((8, 6), (12, 0))
    can_pair = (
        direct_jobs
        and count == 513
        and starts.dtype == torch.int32
        and starts.is_contiguous()
    )
    # Select scratch using shape and device. Gradient alignment can change
    # between capture and replay and only affects the reduction kernel.
    hopper = (
        can_pair
        and capability == _HOPPER
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
        and tokens * heads * width <= 2**31
        and (heads, groups, width) == (16, 2, 256)
    )
    ordered = key_ordered and hopper and tokens >= 4096
    window = 4096 if ordered else min(tokens, 2048)
    pair = None
    if can_pair:
        from .selected_block_pairs import pair_kernel

        pair = pair_kernel(q.device, coalesce=ordered)
    bins = triton.cdiv(keys, block_size)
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
    # Preserve the exact allocation recorded by existing plans even when
    # the device or pointer alignment selects a larger reduction job.
    # Both kernels index the flat buffer with the actual per-job stride.
    min_job_size = 64
    jobs = None
    if direct_jobs:
        capacity = bins + triton.cdiv(window * count, min_job_size)
        jobs = torch.empty(batch * capacity, dtype=torch.int32, device=q.device)
    # The pair tags die at the scatter. Reuse the first part of the
    # coefficient buffer, filled by the query pass immediately afterwards.
    pairs = coeff if pair is not None else None
    query_pairs = None
    kv_reduce = None
    pack = None
    if pair is not None and hopper and window >= 2048:
        from .selected_query_pairs import PAIR_PITCH, query_pair_kernel

        query_pairs = query_pair_kernel(q.device)
        # The warp kernel loads eight consecutive BF16 values per lane.
        if q.data_ptr() % 16 == 0 and grad.data_ptr() % 16 == 0:
            from .selected_kv_hopper import kv_kernel, pack_kernel

            kv_reduce = kv_kernel(q.device, window=window)
            # After the query pass the pair metadata is dead. Reuse
            # unwritten dQ rows for one window each of Q and dO, with
            # the original batch stride. The last windows read Q/dO in place.
            if tokens >= 3 * window:
                pack = pack_kernel(q.device, window=window)
                packed_kv = kv_kernel(q.device, packed=True, window=window)
                packed_inputs = dq[:, -2 * window :]
        # The union needs WINDOW * PAIR_PITCH INT32 words per batch.
        # One BF16 dQ row holds 2,048 words. Borrow only the tail
        # only while disjoint from this window. The ordinary kernel fills
        # every borrowed row before dQ is returned. No extra allocation.
        scratch_rows = triton.cdiv(window * PAIR_PITCH, heads * width // 2)
        scratch = dq[:, -scratch_rows:].view(torch.int32)
    per_job = 128 if kv_reduce is not None else min_job_size
    for first in range(0, tokens, window):
        rows = min(window, tokens - first)
        grid = (triton.cdiv(rows * count, 256), batch)
        paired = query_pairs is not None and first + rows <= tokens - scratch_rows
        selected, offset, stride, base = starts, first, tokens, origin
        if ordered and paired:
            # The tags and ordered starts die once query_pairs has built
            # the union. Pack them side by side in the as-yet unused tile
            # where dQ will write the coefficients for dK/dV.
            size = batch * window * count
            selected = coeff.view(-1)[size : 2 * size]
            _order_selected_keys[(rows, batch)](starts, selected, first, tokens, count)
            offset, stride, base = 0, rows, origin + first
        counts.zero_()
        cursor.zero_()
        if pair is not None:
            pair(
                grid=(rows, batch, 1),
                block=(256, 1, 1),
                args=[selected, counts, pairs, offset, stride, bins, window, base],
            )
        else:
            _selected_gqa_backward_group_starts[grid](
                starts,
                counts,
                None,
                None,
                None,
                None,
                None,
                None,
                per_job,
                origin,
                first,
                rows,
                keys,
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
            selected,
            counts,
            ends,
            cursor,
            members,
            job_ends,
            jobs,
            pairs,
            per_job,
            base,
            offset,
            rows,
            keys,
            stride,
            count,
            block_size,
            window,
            True,
            256,
        )
        if paired:
            query_pairs(
                grid=(rows // 2, batch, 1),
                block=(256, 1, 1),
                args=[selected, scratch, offset, stride, scratch.stride(0), PAIR_PITCH],
            )
        programs = rows // 2 if paired else rows
        _selected_gqa_backward_queries[(programs, groups, batch)](
            q,
            k,
            v,
            scratch if paired else starts,
            out,
            lse,
            grad,
            dq,
            coeff,
            origin,
            first,
            keys,
            tokens,
            heads,
            groups,
            width,
            count,
            block_size,
            window,
            32,
            narrow and not paired,
            PAIR_PITCH if paired else 0,
            num_warps=2 if paired or narrow else 4,
            num_stages=3,
        )
        max_jobs = min(rows * count, bins) + triton.cdiv(rows * count, per_job)
        if kv_reduce is not None:
            packed = pack is not None and first + rows <= tokens - 2 * window
            if packed:
                pack(
                    grid=(rows, groups, batch),
                    block=(128, 1, 1),
                    args=[q, grad, packed_inputs, first, tokens],
                )
            reduce_kv = packed_kv if packed else kv_reduce
            reduce_kv(
                grid=(max_jobs, groups, batch),
                block=(128, 1, 1),
                args=[
                    packed_inputs if packed else q,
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
                    per_job,
                    keys,
                ],
            )
            continue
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
            keys,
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
            pair is not None,
            num_warps=4,
            num_stages=1,
        )
    if ordered:
        # Release the coefficient tile before both full BF16 outputs
        # become live. Preserve allocation order for archived graphs.
        del coeff, pairs, selected
    return dq, dk.to(k.dtype), dv.to(v.dtype)
