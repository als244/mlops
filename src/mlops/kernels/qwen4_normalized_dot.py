"""Per-stream Qwen4 lexical affinity with checkpoint rounding and on-chip norms."""

import torch
import triton
import triton.language as tl


@triton.jit
def _affinity(
    K,
    Q,
    WK,
    WQ,
    DY,
    STAT_K,
    STAT_Q,
    OUT,
    DK,
    DQ,
    DWK,
    DWQ,
    ROWS: tl.constexpr,
    GROUPS: tl.constexpr,
    WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    tile = tl.program_id(0)
    group = tl.program_id(1)
    row = tile.to(tl.int64) * BT + tl.arange(0, BT)
    col = tl.arange(0, BD)
    token_group = row * GROUPS + group
    off = token_group[:, None] * WIDTH + col[None, :]
    mask = (row[:, None] < ROWS) & (col[None, :] < WIDTH)
    k = tl.load(K + off, mask, 0).to(tl.float32)
    q = tl.load(Q + off, mask, 0).to(tl.float32)
    gk = 1.0 + tl.load(WK + group * WIDTH + col, col < WIDTH, 0).to(tl.float32)
    gq = 1.0 + tl.load(WQ + group * WIDTH + col, col < WIDTH, 0).to(tl.float32)
    if DY is None:
        rk = 1.0 / tl.sqrt(tl.sum(k * k, 1) / WIDTH + EPS)
        rq = 1.0 / tl.sqrt(tl.sum(q * q, 1) / WIDTH + EPS)
        tl.store(STAT_K + token_group, rk, row < ROWS)
        tl.store(STAT_Q + token_group, rq, row < ROWS)
    else:
        rk = tl.load(STAT_K + token_group, row < ROWS, 0)
        rq = tl.load(STAT_Q + token_group, row < ROWS, 0)
    nk = k * rk[:, None]
    nq = q * rq[:, None]
    dtype: tl.constexpr = K.dtype.element_ty
    k_gain = (nk * gk[None, :]).to(dtype).to(tl.float32)
    q_gain = (nq * gq[None, :]).to(dtype).to(tl.float32)
    if DY is None:
        product = (k_gain * q_gain).to(dtype).to(tl.float32)
        tl.store(OUT + token_group, tl.sum(product, 1), row < ROWS)
    else:
        dy = tl.load(DY + token_group, row < ROWS, 0).to(tl.float32)
        dk_gain = (dy[:, None] * q_gain).to(dtype).to(tl.float32)
        dq_gain = (dy[:, None] * k_gain).to(dtype).to(tl.float32)
        dk_norm = dk_gain * gk[None, :]
        dq_norm = dq_gain * gq[None, :]
        dk = rk[:, None] * (dk_norm - nk * (tl.sum(nk * dk_norm, 1) / WIDTH)[:, None])
        dq = rq[:, None] * (dq_norm - nq * (tl.sum(nq * dq_norm, 1) / WIDTH)[:, None])
        tl.store(DK + off, dk, mask)
        tl.store(DQ + off, dq, mask)
        partial = (tile.to(tl.int64) * GROUPS + group) * WIDTH + col
        if DWK is not None:
            tl.store(DWK + partial, tl.sum(nk * dk_gain, 0), col < WIDTH)
        if DWQ is not None:
            tl.store(DWQ + partial, tl.sum(nq * dq_gain, 0), col < WIDTH)


def affinity(
    k,
    q,
    wk,
    wq,
    eps,
    *,
    grad=None,
    stats=None,
    need_gains=(False, False),
    grad_dtype=None,
):
    groups, width = wk.shape
    rows = k.numel() // (groups * width)
    block_width = triton.next_power_of_2(width)
    tile = max(1, min(32, 8192 // block_width))
    programs = triton.cdiv(rows, tile)
    if grad is None:
        out = k.new_empty(k.shape[:-1])
        rk = torch.empty_like(out, dtype=torch.float32)
        rq = torch.empty_like(rk)
        dk = dq = dwk = dwq = None
    else:
        out = None
        rk, rq = stats
        dk, dq = (x.new_empty(x.shape) for x in (k, q))
        dwk, dwq = (
            k.new_empty((programs, groups, width), dtype=torch.float32)
            if need
            else None
            for need in need_gains
        )
    if rows:
        _affinity[(programs, groups)](
            k.contiguous(),
            q.contiguous(),
            wk.contiguous(),
            wq.contiguous(),
            None if grad is None else grad.contiguous(),
            rk,
            rq,
            out,
            dk,
            dq,
            dwk,
            dwq,
            rows,
            groups,
            width,
            eps,
            tile,
            block_width,
            num_warps=4,
            enable_fp_fusion=False,
        )
    if grad is None:
        return out, rk, rq

    def finish(partial, w):
        dtype = grad_dtype or w.dtype
        return (
            w.new_empty(0, dtype=dtype) if partial is None else partial.sum(0).to(dtype)
        )

    return dk, dq, finish(dwk, wk), finish(dwq, wq)
