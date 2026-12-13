"""Qwen4 elementwise stream gates. Reductions stay in registers."""

import triton
import triton.language as tl


@triton.jit
def _mix(
    X,
    LOGIT,
    DY,
    Y,
    DX,
    DL,
    G: tl.constexpr,
    D: tl.constexpr,
    BG: tl.constexpr,
    BD: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    g = tl.arange(0, BG)[:, None]
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    off = (token * G + g) * D + d[None, :]
    mask = (g < G) & (d[None, :] < D)
    dtype: tl.constexpr = X.dtype.element_ty
    x = tl.load(X + off, mask, 0).to(tl.float32)
    gate = (
        tl.sigmoid(tl.load(LOGIT + off, mask, 0).to(tl.float32))
        .to(dtype)
        .to(tl.float32)
    )
    if DY is None:
        prod = (x * gate).to(dtype).to(tl.float32)
        tl.store(Y + token * D + d, tl.sum(tl.where(g < G, prod, 0.0), 0) / G, d < D)
    else:
        dy = tl.load(DY + token * D + d, d < D, 0).to(tl.float32)
        delta = (dy / G).to(dtype).to(tl.float32)
        tl.store(DX + off, delta[None, :] * gate, mask)
        dgate = (delta[None, :] * x).to(dtype).to(tl.float32)
        tl.store(DL + off, dgate * (1.0 - gate) * gate, mask)


@triton.jit
def _inject(
    X,
    BRANCH,
    GATE,
    DY,
    Y,
    DB,
    DG,
    G: tl.constexpr,
    D: tl.constexpr,
    BG: tl.constexpr,
    BD: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    groups = tl.arange(0, BG)
    cols = tl.arange(0, BD)
    off = (token * G + groups[:, None]) * D + cols[None, :]
    mask = (groups[:, None] < G) & (cols[None, :] < D)
    dtype: tl.constexpr = BRANCH.dtype.element_ty
    branch = tl.load(BRANCH + token * D + cols, cols < D, 0).to(tl.float32)
    gate = tl.load(GATE + token * G + groups, groups < G, 0).to(tl.float32)
    if DY is None:
        value = tl.load(X + off, mask, 0).to(tl.float32)
        update = (gate[:, None] * branch[None, :]).to(dtype).to(tl.float32)
        tl.store(Y + off, value + update, mask)
    else:
        dy = tl.load(DY + off, mask, 0).to(tl.float32)
        db = (dy * gate[:, None]).to(dtype).to(tl.float32)
        dg = (dy * branch[None, :]).to(dtype).to(tl.float32)
        tl.store(DB + token * D + cols, tl.sum(db, 0), cols < D)
        tl.store(DG + token * G + groups, tl.sum(dg, 1), groups < G)


def mix(x, logits, grad=None, *, out=None):
    groups, width = x.shape[-2:]
    tokens = x.numel() // (groups * width)
    if grad is None and out is None:
        out = x.new_empty((*x.shape[:-2], width))
    dx, dl = (
        (None, None)
        if grad is None
        else (x.new_empty(x.shape), logits.new_empty(logits.shape))
    )
    tile = min(512, triton.next_power_of_2(width))
    if tokens:
        _mix[(tokens, triton.cdiv(width, tile))](
            x.contiguous(),
            logits.contiguous(),
            None if grad is None else grad.contiguous(),
            out,
            dx,
            dl,
            groups,
            width,
            triton.next_power_of_2(groups),
            tile,
            enable_fp_fusion=False,
        )
    return out if grad is None else (dx, dl)


def inject(residual, branch, gate, grad=None, *, out=None):
    groups, width = gate.shape[-1], branch.shape[-1]
    tokens = branch.numel() // width
    if grad is None and out is None:
        out = residual.new_empty(residual.shape)
    db, dg = (
        (None, None)
        if grad is None
        else (branch.new_empty(branch.shape), gate.new_empty(gate.shape))
    )
    if tokens:
        _inject[(tokens,)](
            None if residual is None else residual.contiguous(),
            branch.contiguous(),
            gate.contiguous(),
            None if grad is None else grad.contiguous(),
            out,
            db,
            dg,
            groups,
            width,
            triton.next_power_of_2(groups),
            triton.next_power_of_2(width),
            enable_fp_fusion=False,
            num_warps=8,
        )
    return out if grad is None else (db, dg)
