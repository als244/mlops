"""Packed Engram hash indices and dilated channelwise SiLU convolution."""

import torch
import triton
import triton.language as tl


@triton.jit
def _hash(
    TOK,
    POS,
    MUL,
    SIZES,
    START,
    OUT,
    T: tl.constexpr,
    EOS: tl.constexpr,
    ORDERS: tl.constexpr,
    HEADS: tl.constexpr,
    BT: tl.constexpr,
    BH: tl.constexpr,
):
    b = tl.program_id(1)
    t = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    index = b.to(tl.int64) * T + t
    h = tl.arange(0, BH)
    pos = tl.load(POS + index, t < T, 0)
    token = tl.load(TOK + index, t < T, EOS).to(tl.int64)
    mixed = token * tl.load(MUL)
    valid = t < T
    for lag in tl.static_range(1, ORDERS + 1):
        previous = tl.load(TOK + index - lag, (t >= lag) & (t < T), EOS).to(tl.int64)
        valid = valid & (pos >= lag) & (previous != EOS)
        mixed = mixed ^ (tl.where(valid, previous, EOS) * tl.load(MUL + lag))
        head = (lag - 1) * HEADS + h
        size = tl.maximum(1, tl.load(SIZES + head, h < HEADS, 1))
        mod = mixed[:, None] % size[None, :]
        mod = tl.where(mod < 0, mod + size[None, :], mod)
        start = tl.load(START + head, h < HEADS, 0)
        tl.store(
            OUT + index[:, None] * (ORDERS * HEADS) + head[None, :],
            mod + start[None, :],
            (t[:, None] < T) & (h[None, :] < HEADS),
        )


def hash_indices(tokens, positions, multipliers, sizes, offsets, eos):
    batch, length = tokens.shape
    orders = multipliers.numel() - 1
    heads = sizes.numel() // orders
    out = tokens.new_empty((batch, length, sizes.numel()), dtype=torch.int64)
    if batch and length:
        _hash[(triton.cdiv(length, 32), batch)](
            tokens.contiguous(),
            positions.contiguous(),
            multipliers.contiguous(),
            sizes.contiguous(),
            offsets.contiguous(),
            out,
            length,
            eos,
            orders,
            heads,
            32,
            triton.next_power_of_2(heads),
        )
    return out


@triton.jit
def _silu_grad(dy, pre):
    x = pre.to(tl.float32)
    s = tl.sigmoid(x)
    return (dy.to(tl.float32) * (s * (1.0 + x * (1.0 - s)))).to(dy.dtype).to(tl.float32)


@triton.jit
def _conv(
    X,
    W,
    P,
    R,
    DY,
    Z,
    OUT,
    T: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    DIL: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    b = tl.program_id(2)
    t = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    col = tl.program_id(1) * BC + tl.arange(0, BC)
    index = b.to(tl.int64) * T + t
    off = index[:, None] * C + col[None, :]
    mask = (t[:, None] < T) & (col[None, :] < C)
    acc = tl.full((BT, BC), 0.0, tl.float32)
    if DY is None:
        pos = tl.load(P + index, t < T, 0)
    for tap in tl.static_range(K):
        lag = tap * DIL
        w = tl.load(W + col * K + K - 1 - tap, col < C, 0).to(tl.float32)
        if DY is None:
            ok = (pos >= lag) & (t >= lag)
            val = tl.load(X + off - lag * C, mask & ok[:, None], 0).to(tl.float32)
        else:
            future = t + lag < T
            future_pos = tl.load(P + index + lag, future, -1)
            active = mask & future[:, None] & (future_pos >= lag)[:, None]
            dy = tl.load(DY + off + lag * C, active, 0)
            z = tl.load(Z + off + lag * C, active, 0)
            val = _silu_grad(dy, z)
        acc += val * w[None, :]
    if DY is None:
        dtype: tl.constexpr = X.dtype.element_ty
        pre = acc.to(dtype)
        x = pre.to(tl.float32)
        silu = (x * tl.sigmoid(x)).to(dtype).to(tl.float32)
        residual = tl.load(R + off, mask, 0).to(tl.float32)
        tl.store(Z + off, pre, mask)
        tl.store(OUT + off, silu + residual, mask)
    else:
        tl.store(OUT + off, acc, mask)


@triton.jit
def _conv_dw(
    X,
    P,
    DY,
    Z,
    PARTIAL,
    T: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    DIL: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    b = tl.program_id(2)
    tile = tl.program_id(0)
    t = tile.to(tl.int64) * BT + tl.arange(0, BT)
    col = tl.program_id(1) * BC + tl.arange(0, BC)
    index = b.to(tl.int64) * T + t
    off = index[:, None] * C + col[None, :]
    mask = (t[:, None] < T) & (col[None, :] < C)
    pos = tl.load(P + index, t < T, 0)
    delta = _silu_grad(tl.load(DY + off, mask, 0), tl.load(Z + off, mask, 0))
    for tap in tl.static_range(K):
        lag = tap * DIL
        val = tl.load(
            X + off - lag * C, mask & ((t >= lag) & (pos >= lag))[:, None], 0
        ).to(tl.float32)
        dw = tl.sum(delta * val, 0)
        idx = ((b.to(tl.int64) * tl.num_programs(0) + tile) * C + col) * K + K - 1 - tap
        tl.store(PARTIAL + idx, dw, col < C)


def conv(x, weight, positions, residual, dilation):
    b, t, c = x.shape
    out, pre = x.new_empty(x.shape), x.new_empty(x.shape)
    if x.numel():
        _conv[(triton.cdiv(t, 8), triton.cdiv(c, 128), b)](
            x.contiguous(),
            weight.contiguous(),
            positions.contiguous(),
            residual.contiguous(),
            None,
            pre,
            out,
            t,
            c,
            weight.shape[-1],
            dilation,
            8,
            128,
            enable_fp_fusion=False,
        )
    return out, pre


def conv_backward(grad, x, weight, positions, pre, dilation, need_weight):
    b, t, c = grad.shape
    dy = grad.contiguous()
    p = positions.contiguous()
    dx = grad.new_empty(grad.shape)
    if grad.numel():
        _conv[(triton.cdiv(t, 8), triton.cdiv(c, 128), b)](
            None,
            weight.contiguous(),
            p,
            None,
            dy,
            pre,
            dx,
            t,
            c,
            weight.shape[-1],
            dilation,
            8,
            128,
            enable_fp_fusion=False,
        )
    if not need_weight:
        return dx, weight.new_empty(0)
    tiles = triton.cdiv(t, 64)
    parts = weight.new_empty((b * tiles, *weight.shape), dtype=torch.float32)
    if grad.numel():
        _conv_dw[(tiles, triton.cdiv(c, 32), b)](
            x.contiguous(),
            p,
            dy,
            pre,
            parts,
            t,
            c,
            weight.shape[-1],
            dilation,
            64,
            32,
            enable_fp_fusion=False,
        )
    return dx, parts.sum(0).to(weight.dtype)
