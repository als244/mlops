"""Per-token FP32 attention over a small number of residual streams."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _stream_addresses(
    X, row, streams, features, S: tl.constexpr, D: tl.constexpr, SEPARATE: tl.constexpr
):
    if SEPARATE:
        bases = tl.full(streams.shape, 0, tl.uint64)
        for i in tl.static_range(S):
            bases = tl.where(streams == i, X[i].to(tl.uint64), bases)
        ptrs = bases.to(tl.pointer_type(X[0].dtype.element_ty))
        return ptrs[:, None] + row * D + features[None, :]
    else:
        return X + (row * S + streams[:, None]) * D + features[None, :]


@triton.jit
def _residual_states(
    X,
    row,
    streams,
    features,
    S: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
    SEPARATE: tl.constexpr,
):
    mask = (streams[:, None] < S) & (features[None, :] < D)
    ptrs = _stream_addresses(X, row, streams, features, S, D, SEPARATE)
    raw = tl.load(ptrs, mask, other=0.0).to(tl.float32)
    inverse = tl.rsqrt(tl.sum(raw * raw, axis=1) / D + EPS)
    return raw * inverse[:, None], inverse


@triton.jit
def _residual_prob(values, query, streams, S: tl.constexpr, D: tl.constexpr):
    scores = tl.sum(values * query[None, :], axis=1) * (D**-0.5)
    scores = tl.where(streams < S, scores, -float("inf"))
    numerator = tl.exp(scores - tl.max(scores, axis=0))
    return tl.div_rn(numerator, tl.sum(numerator, axis=0))


@triton.jit
def _attention_residual_fwd(
    X,
    Q,
    Y,
    S: tl.constexpr,
    D: tl.constexpr,
    NQ: tl.constexpr,
    EPS: tl.constexpr,
    BS: tl.constexpr,
    BD: tl.constexpr,
    SEPARATE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s, d = tl.arange(0, BS), tl.arange(0, BD)
    value, _ = _residual_states(X, row, s, d, S, D, EPS, SEPARATE)
    for i in tl.static_range(NQ):
        query = tl.load(Q + i * D + d, d < D, other=0.0)
        prob = _residual_prob(value, query, s, S, D)
        result = tl.sum(prob[:, None] * value, axis=0)
        tl.store(Y + (row * NQ + i) * D + d, result, d < D)


@triton.jit
def _attention_residual_bwd(
    X,
    Q,
    Grad,
    DX,
    PartialDQ,
    S: tl.constexpr,
    D: tl.constexpr,
    NQ: tl.constexpr,
    EPS: tl.constexpr,
    DX_MASK: tl.constexpr,
    DQ_NEEDED: tl.constexpr,
    GRAD_STRIDES: tl.constexpr,
    BS: tl.constexpr,
    BD: tl.constexpr,
    SEPARATE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s, d = tl.arange(0, BS), tl.arange(0, BD)
    value, inverse = _residual_states(X, row, s, d, S, D, EPS, SEPARATE)
    dv = tl.full((BS, BD), 0, tl.float32)
    for i in tl.static_range(NQ):
        query = tl.load(Q + i * D + d, d < D, other=0.0)
        grad = tl.load(
            Grad + row * GRAD_STRIDES[0] + i * GRAD_STRIDES[1] + d * GRAD_STRIDES[2],
            d < D,
            other=0.0,
        ).to(tl.float32)
        prob = _residual_prob(value, query, s, S, D)
        dp = tl.sum(value * grad[None, :], axis=1)
        ds = prob * (dp - tl.sum(dp * prob, axis=0)) * (D**-0.5)
        if DX_MASK:
            dv += prob[:, None] * grad[None, :] + ds[:, None] * query[None, :]
        if DQ_NEEDED:
            dq = tl.sum(ds[:, None] * value, axis=0)
            tl.store(PartialDQ + (row * NQ + i) * D + d, dq, d < D)
    if DX_MASK:
        dx = (dv - value * (tl.sum(dv * value, axis=1) / D)[:, None]) * inverse[:, None]
        tl.store(
            _stream_addresses(DX, row, s, d, S, D, SEPARATE),
            dx,
            (((1 << s[:, None]) & DX_MASK) != 0) & (s[:, None] < S) & (d[None, :] < D),
        )


def _geometry(states):
    if isinstance(states, tuple):
        return states[0], states[0].shape[:-1], len(states), states[0].shape[-1]
    return states, states.shape[:-2], *states.shape[-2:]


def supports(states, queries):
    first, _, s, d = _geometry(states)
    contiguous = (
        all(x.is_contiguous() for x in states)
        if isinstance(states, tuple)
        else states.is_contiguous()
    )
    return (
        first.is_cuda
        and contiguous
        and queries.is_contiguous()
        and 0 < s <= 8
        and 0 < d <= 4096
        and 0 < queries.numel() // d <= 4
    )


def forward(states, queries, eps):
    first, prefix, s, d = _geometry(states)
    rows, nq = math.prod(prefix), queries.numel() // d
    out = first.new_empty((*prefix, nq, d))
    if rows:
        _attention_residual_fwd[(rows,)](
            states,
            queries,
            out,
            s,
            d,
            nq,
            eps,
            triton.next_power_of_2(s),
            triton.next_power_of_2(d),
            isinstance(states, tuple),
            num_warps=8,
            enable_fp_fusion=False,
        )
    return out


def backward(grad, states, queries, eps, need_states, need_queries):
    first, prefix, s, d = _geometry(states)
    rows, nq = math.prod(prefix), queries.numel() // d
    separate = isinstance(states, tuple)
    if separate:
        dx = [
            torch.empty_like(x)
            for x, need in zip(states, need_states, strict=True)
            if need
        ]
        grads = iter(dx)
        destinations = tuple(next(grads) if need else first for need in need_states)
        mask = sum(1 << i for i, need in enumerate(need_states) if need)
    else:
        dx = torch.empty_like(states) if need_states else None
        destinations = dx if need_states else states
        mask = (1 << s) - 1 if need_states else 0
    partial = queries.new_empty((rows, nq, d)) if need_queries else None
    if rows and (mask or need_queries):
        row_grad = grad.reshape(rows, nq, d)
        _attention_residual_bwd[(rows,)](
            states,
            queries,
            row_grad,
            destinations,
            first if partial is None else partial,
            s,
            d,
            nq,
            eps,
            mask,
            need_queries,
            row_grad.stride(),
            triton.next_power_of_2(s),
            triton.next_power_of_2(d),
            separate,
            num_warps=8,
            enable_fp_fusion=False,
        )
    return dx, partial.sum(0).reshape_as(queries) if need_queries else None
