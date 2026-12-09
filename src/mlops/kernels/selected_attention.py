"""Online softmax over selected causal key blocks, shared by all grouped heads."""

import torch
import triton
import triton.language as tl


@triton.jit
def _attention(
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
    _attention[(tokens, groups, batch)](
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
        32,
        max(16, triton.next_power_of_2(heads // groups)),
        backward,
        num_warps=4,
    )
    return (dq, dk.to(k.dtype), dv.to(v.dtype)) if backward else (out, lse)


def block_scores(q, pooled, ends, positions, first, block_size):
    from .pooled_indexer import _pooled_scores_kernel

    count, heads, width = q.shape
    scores = torch.empty((count, pooled.shape[0]), device=q.device, dtype=torch.float32)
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
