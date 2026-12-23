"""Tiled causal GQA with query-relative logits, a learned sink and packed positions."""

import torch
import triton
import triton.language as tl


@triton.jit
def _base(ptr, batch, head, strides: tl.constexpr):
    return ptr + batch.to(tl.int64) * strides[0] + head.to(tl.int64) * strides[1]


@triton.jit
def _matrix(base, rows, features, strides: tl.constexpr, T: tl.constexpr):
    return tl.load(
        base + rows[:, None].to(tl.int64) * strides[2] + features[None, :] * strides[3],
        rows[:, None] < T,
        other=0,
    )


@triton.jit
def _scores(
    q,
    k,
    profile,
    qi,
    ki,
    position,
    sp: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    W: tl.constexpr,
    PREFIX: tl.constexpr,
):
    dtype: tl.constexpr = q.dtype
    age = qi[:, None] + PREFIX - ki[None, :]
    bias = tl.load(
        profile + qi[:, None].to(tl.int64) * sp[2] + age * sp[3],
        (qi[:, None] < T) & (age >= 0) & (age < R),
        other=0,
    )
    rounded = tl.dot(q, tl.trans(k)).to(dtype)
    scaled = (rounded.to(tl.float32) * (D**-0.5)).to(dtype)
    score = (scaled.to(tl.float32) + bias.to(tl.float32)).to(dtype).to(tl.float32)
    allowed = (age >= 0) & (age <= position[:, None]) & (ki[None, :] < T + PREFIX)
    if W:
        allowed &= age < W
    return tl.where(allowed, score, -float("inf"))


@triton.jit
def _visible_start(qi, position, BK: tl.constexpr, W: tl.constexpr):
    # A query at i can use keys starting at i - position[i]. Take the union
    # over the tile so a document boundary may fall anywhere inside it.
    lookback = tl.minimum(tl.maximum(position, 0), qi).to(tl.int32)
    if W:
        lookback = tl.minimum(lookback, W - 1)
    return tl.min(qi - lookback, 0) // BK * BK


@triton.jit
def _relative_row_stats(
    Q,
    K,
    V,
    P,
    S,
    Pos,
    Grad,
    Stats,
    KeyEnds,
    sq: tl.constexpr,
    sk: tl.constexpr,
    sv: tl.constexpr,
    sp: tl.constexpr,
    ss: tl.constexpr,
    sx: tl.constexpr,
    sg: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    PREFIX: tl.constexpr,
    BACKWARD: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
):
    tile, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    qi = tile * BQ + tl.arange(0, BQ)
    d = tl.arange(0, D)
    kh = head // (H // G)
    q = _matrix(_base(Q, batch, head, sq), qi, d, sq, T)
    key, profile = _base(K, batch, kh, sk), _base(P, batch, head, sp)
    pos = tl.load(Pos + batch * sx[0] + qi * sx[1], qi < T, other=0)
    maximum = tl.load(_base(S, batch, head, ss) + qi * ss[2], qi < T, other=0).to(
        tl.float32
    )
    # The sink is the initial softmax entry with value zero.
    denominator = tl.full((BQ,), 1, tl.float32)
    weighted_grad = tl.full((BQ,), 0, tl.float32)
    if BACKWARD:
        grad = _matrix(_base(Grad, batch, head, sg), qi, d, sg, T)
        value = _base(V, batch, kh, sv)
    start = _visible_start(qi + PREFIX, pos, BK, W)
    if BACKWARD:
        # A prefix maximum over key tiles gives the last possible query for
        # each K/V gradient, including when several documents share a tile.
        tl.atomic_max(
            KeyEnds + batch * tl.cdiv(T + PREFIX, BK) + start // BK,
            tl.minimum(T, (tile + 1) * BQ),
            mask=head == 0,
            sem="relaxed",
        )
    for left in range(start, tl.minimum(T, (tile + 1) * BQ) + PREFIX, BK):
        ki = left + tl.arange(0, BK)
        k = _matrix(key, ki, d, sk, T + PREFIX)
        score = _scores(q, k, profile, qi, ki, pos, sp, R, D, T, W, PREFIX)
        new_max = tl.maximum(maximum, tl.max(score, 1))
        rescale = tl.exp(maximum - new_max)
        numerators = tl.exp(score - new_max[:, None])
        denominator = denominator * rescale + tl.sum(numerators, 1)
        if BACKWARD:
            v = _matrix(value, ki, d, sv, T + PREFIX)
            dp = tl.dot(grad, tl.trans(v)).to(q.dtype).to(tl.float32)
            weighted_grad = weighted_grad * rescale + tl.sum(numerators * dp, 1)
        maximum = new_max
    row = ((batch * H + head).to(tl.int64) * T + qi) * (3 if BACKWARD else 2)
    inv = tl.div_rn(1.0, denominator)
    tl.store(Stats + row, maximum, qi < T)
    tl.store(Stats + row + 1, inv, qi < T)
    if BACKWARD:
        tl.store(Stats + row + 2, weighted_grad * inv, qi < T)


@triton.jit
def _relative_rows(
    Q,
    K,
    V,
    P,
    S,
    Pos,
    Grad,
    Stats,
    Out,
    DP,
    DS,
    sq: tl.constexpr,
    sk: tl.constexpr,
    sv: tl.constexpr,
    sp: tl.constexpr,
    ss: tl.constexpr,
    sx: tl.constexpr,
    sg: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    PREFIX: tl.constexpr,
    BACKWARD: tl.constexpr,
    TOKEN_MAJOR_PROFILE: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
):
    tile, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    qi = tile * BQ + tl.arange(0, BQ)
    d = tl.arange(0, D)
    kh = head // (H // G)
    q = _matrix(_base(Q, batch, head, sq), qi, d, sq, T)
    key, value = _base(K, batch, kh, sk), _base(V, batch, kh, sv)
    profile = _base(P, batch, head, sp)
    pos = tl.load(Pos + batch * sx[0] + qi * sx[1], qi < T, other=0)
    row = (batch * H + head).to(tl.int64) * T + qi
    stat = Stats + row * (3 if BACKWARD else 2)
    maximum = tl.load(stat, qi < T, other=0)
    inv = tl.load(stat + 1, qi < T, other=0)
    if BACKWARD:
        delta = tl.load(stat + 2, qi < T, other=0)
        profile_row = (
            (batch.to(tl.int64) * T + qi) * H + head if TOKEN_MAJOR_PROFILE else row
        )
        sink = tl.load(_base(S, batch, head, ss) + qi * ss[2], qi < T, other=0).to(
            tl.float32
        )
        tl.store(DS + row, -delta * tl.exp(sink - maximum) * inv, qi < T)
        grad = _matrix(_base(Grad, batch, head, sg), qi, d, sg, T)
    result = tl.full((BQ, D), 0, tl.float32)
    start = _visible_start(qi + PREFIX, pos, BK, W)
    for left in range(start, tl.minimum(T, (tile + 1) * BQ) + PREFIX, BK):
        ki = left + tl.arange(0, BK)
        k = _matrix(key, ki, d, sk, T + PREFIX)
        v = _matrix(value, ki, d, sv, T + PREFIX)
        score = _scores(q, k, profile, qi, ki, pos, sp, R, D, T, W, PREFIX)
        p = tl.exp(score - maximum[:, None]) * inv[:, None]
        if BACKWARD:
            dp = tl.dot(grad, tl.trans(v)).to(q.dtype).to(tl.float32)
            ds = (p * (dp - delta[:, None])).to(q.dtype)
            age = qi[:, None] + PREFIX - ki[None, :]
            tl.store(
                DP + profile_row[:, None] * R + age,
                ds,
                (qi[:, None] < T) & (ki[None, :] < T + PREFIX) & (age >= 0) & (age < R),
            )
            dot_grad = (ds.to(tl.float32) * (D**-0.5)).to(q.dtype)
            result += tl.dot(dot_grad, k)
        else:
            # Normalized probabilities round to the activation dtype before PV.
            result += tl.dot(p.to(q.dtype), v)
    tl.store(Out + row[:, None] * D + d[None, :], result, qi[:, None] < T)


@triton.jit
def _relative_kv_grad(
    Q,
    K,
    V,
    P,
    Pos,
    Grad,
    Stats,
    KeyEnds,
    DK,
    DV,
    sq: tl.constexpr,
    sk: tl.constexpr,
    sv: tl.constexpr,
    sp: tl.constexpr,
    sx: tl.constexpr,
    sg: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    PREFIX: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
):
    tile, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    ki = tile * BK + tl.arange(0, BK)
    d = tl.arange(0, D)
    kh = head // (H // G)
    k = _matrix(_base(K, batch, kh, sk), ki, d, sk, T + PREFIX)
    v = _matrix(_base(V, batch, kh, sv), ki, d, sv, T + PREFIX)
    query, profile, grad_base = (
        _base(Q, batch, head, sq),
        _base(P, batch, head, sp),
        _base(Grad, batch, head, sg),
    )
    dk, dv = tl.full((BK, D), 0, tl.float32), tl.full((BK, D), 0, tl.float32)
    start = tl.maximum(0, tile * BK - PREFIX) // BQ * BQ
    end = tl.load(KeyEnds + batch * tl.cdiv(T + PREFIX, BK) + tile)
    if W:
        end = tl.minimum(end, (tile + 1) * BK + W - 1 - PREFIX)
    for first in range(start, end, BQ):
        qi = first + tl.arange(0, BQ)
        q = _matrix(query, qi, d, sq, T)
        grad = _matrix(grad_base, qi, d, sg, T)
        pos = tl.load(Pos + batch * sx[0] + qi * sx[1], qi < T, other=0)
        score = _scores(q, k, profile, qi, ki, pos, sp, R, D, T, W, PREFIX)
        row = (batch * H + head).to(tl.int64) * T + qi
        maximum = tl.load(Stats + row * 3, qi < T, other=0)
        inv = tl.load(Stats + row * 3 + 1, qi < T, other=0)
        delta = tl.load(Stats + row * 3 + 2, qi < T, other=0)
        p = tl.exp(score - maximum[:, None]) * inv[:, None]
        dp = tl.dot(grad, tl.trans(v)).to(q.dtype).to(tl.float32)
        ds = (p * (dp - delta[:, None])).to(q.dtype)
        dot_grad = (ds.to(tl.float32) * (D**-0.5)).to(q.dtype)
        dk += tl.dot(tl.trans(dot_grad), q)
        dv += tl.dot(tl.trans(p.to(q.dtype)), grad)
    row = (batch * H + head).to(tl.int64) * (T + PREFIX) + ki
    address = row[:, None] * D + d[None, :]
    tl.store(DK + address, dk, ki[:, None] < T + PREFIX)
    tl.store(DV + address, dv, ki[:, None] < T + PREFIX)


def attention(
    q, k, v, profile, sink, positions, window, grad=None, token_major_profile=False
):
    batch, heads, tokens, width = q.shape
    groups, extent = k.shape[1], profile.shape[-1]
    backward = grad is not None
    source = grad if backward else q
    qblock, kblock = 32, 64
    # At the long-context Inkling geometry, the SM120 backward spills registers
    # at four warps. Keep the normalization pass on its original reduction tree.
    tuned = (
        (heads, groups, width, extent) == (24, 8, 128, 1024)
        and tokens >= 8192
        and window in (0, 1024)
        and q.dtype == torch.bfloat16
        and (not backward or token_major_profile)
        and torch.cuda.get_device_capability(q.device) == (12, 0)
    )
    row_kblock = 32 if tuned and not backward else kblock
    gradient_warps = 8 if tuned and backward else 4
    keys = k.shape[2]
    geometry = (heads, groups, tokens, width, extent, window, keys - tokens)
    strides = tuple(x.stride() for x in (q, k, v, profile, sink, positions, source))
    grid = (triton.cdiv(tokens, qblock), heads, batch)
    stats = q.new_empty(
        (batch, heads, tokens, 3 if backward else 2), dtype=torch.float32
    )
    result = q.new_empty(q.shape)
    dp = result
    if backward:
        dp = (
            profile.new_zeros((batch, tokens, heads, extent)).transpose(1, 2)
            if token_major_profile
            else profile.new_zeros(profile.shape)
        )
    ds = sink.new_empty(sink.shape) if backward else result
    key_ends = (
        torch.zeros(
            (batch, triton.cdiv(keys, kblock)), device=q.device, dtype=torch.int32
        )
        if backward
        else None
    )
    args = (q, k, v, profile, sink, positions, source, stats)
    _relative_row_stats[grid](
        *args, key_ends, *strides, *geometry, backward, qblock, kblock, num_warps=4
    )
    _relative_rows[grid](
        *args,
        result,
        dp,
        ds,
        *strides,
        *geometry,
        backward,
        token_major_profile,
        qblock,
        row_kblock,
        num_warps=gradient_warps,
    )
    if not backward:
        return result
    key_ends = key_ends.cummax(dim=1).values
    dk = result.new_empty((batch, heads, keys, width))
    dv = torch.empty_like(dk)
    kv_grid = (triton.cdiv(keys, kblock), heads, batch)
    _relative_kv_grad[kv_grid](
        q,
        k,
        v,
        profile,
        positions,
        grad,
        stats,
        key_ends,
        dk,
        dv,
        q.stride(),
        k.stride(),
        v.stride(),
        profile.stride(),
        positions.stride(),
        grad.stride(),
        *geometry,
        qblock,
        kblock,
        num_warps=gradient_warps,
    )
    # Each query head owns a disjoint reduction. Sum the rounded head gradients
    # in the same group order as repeat_interleave's VJP.
    grouping = (groups, heads // groups)
    return (
        result,
        dk.unflatten(1, grouping).sum(2),
        dv.unflatten(1, grouping).sum(2),
        dp,
        ds,
    )
