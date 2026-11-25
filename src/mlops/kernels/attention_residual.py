"""Per-token FP32 attention over a small number of residual streams."""

import torch
import triton
import triton.language as tl


@triton.jit
def _residual_states(
    X, row, streams, features, S: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr
):
    mask = (streams[:, None] < S) & (features[None, :] < D)
    address = (row * S + streams[:, None]) * D + features[None, :]
    raw = tl.load(X + address, mask, other=0.0).to(tl.float32)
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
):
    row = tl.program_id(0).to(tl.int64)
    s, d = tl.arange(0, BS), tl.arange(0, BD)
    value, _ = _residual_states(X, row, s, d, S, D, EPS)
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
    DX_NEEDED: tl.constexpr,
    DQ_NEEDED: tl.constexpr,
    BS: tl.constexpr,
    BD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s, d = tl.arange(0, BS), tl.arange(0, BD)
    value, inverse = _residual_states(X, row, s, d, S, D, EPS)
    dv = tl.full((BS, BD), 0, tl.float32)
    for i in tl.static_range(NQ):
        query = tl.load(Q + i * D + d, d < D, other=0.0)
        grad = tl.load(Grad + (row * NQ + i) * D + d, d < D, other=0.0).to(tl.float32)
        prob = _residual_prob(value, query, s, S, D)
        dp = tl.sum(value * grad[None, :], axis=1)
        ds = prob * (dp - tl.sum(dp * prob, axis=0)) * (D**-0.5)
        if DX_NEEDED:
            dv += prob[:, None] * grad[None, :] + ds[:, None] * query[None, :]
        if DQ_NEEDED:
            dq = tl.sum(ds[:, None] * value, axis=0)
            tl.store(PartialDQ + (row * NQ + i) * D + d, dq, d < D)
    if DX_NEEDED:
        dx = (dv - value * (tl.sum(dv * value, axis=1) / D)[:, None]) * inverse[:, None]
        tl.store(
            DX + (row * S + s[:, None]) * D + d[None, :],
            dx,
            (s[:, None] < S) & (d[None, :] < D),
        )


def supports(states, queries):
    s, d = states.shape[-2:]
    return (
        states.is_cuda
        and states.is_contiguous()
        and queries.is_contiguous()
        and 0 < s <= 8
        and 0 < d <= 4096
        and 0 < queries.numel() // d <= 4
    )


def forward(states, queries, eps):
    s, d = states.shape[-2:]
    rows, nq = states.numel() // (s * d), queries.numel() // d
    out = states.new_empty((*states.shape[:-2], nq, d))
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
            num_warps=8,
            enable_fp_fusion=False,
        )
    return out


def backward(grad, states, queries, eps, need_states, need_queries):
    s, d = states.shape[-2:]
    rows, nq = states.numel() // (s * d), queries.numel() // d
    dx = torch.empty_like(states) if need_states else None
    partial = queries.new_empty((rows, nq, d)) if need_queries else None
    if rows:
        _attention_residual_bwd[(rows,)](
            states,
            queries,
            grad.contiguous(),
            states if dx is None else dx,
            states if partial is None else partial,
            s,
            d,
            nq,
            eps,
            need_states,
            need_queries,
            triton.next_power_of_2(s),
            triton.next_power_of_2(d),
            num_warps=8,
            enable_fp_fusion=False,
        )
    return dx, partial.sum(0).reshape_as(queries) if need_queries else None
