"""Opaque forward and VJP for KDA with a chronological context group.

Use FLA's device kernels directly. Its public CP context is prepared from a
single pack on the host, whereas execution replays with new lengths on CUDA.
"""

import torch

from ...dispatch import attention_costs as costs
from ...dispatch.costs import flop_formula
from ..builtin.context_parallel import _group


@torch.library.custom_op("mlops::kimi_delta_attention_context_fwd", mutates_args=())
def forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cumulative: torch.Tensor,
    chunks: torch.Tensor,
    edges: torch.Tensor,
    size: int,
    name: str,
    backend: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from ...kernels.kda.context import BoundaryStates
    from ...kernels.kda.execution import _define_unused_triangle
    from ...kernels.kda.execution import forward as run

    y, gates, aqk, akk, initial = run(
        q[None],
        k[None],
        v[None],
        g[None],
        beta[None],
        cumulative,
        chunks,
        q.shape[-1] ** -0.5,
        ieee=backend.endswith(".ieee"),
        context=BoundaryStates(edges, _group(name, size)),
    )
    _define_unused_triangle[(len(chunks), q.shape[1])](
        aqk, cumulative, chunks, q.shape[1]
    )
    return y[0], gates[0], aqk[0], akk[0], initial


@forward.register_fake
def _fake(q, k, v, g, beta, cumulative, chunks, edges, size, name, backend):
    mats = (*beta.shape, 64)
    initial = g.new_empty(q.shape[1], q.shape[2], v.shape[2])
    return (
        torch.empty_like(v),
        torch.empty_like(g),
        q.new_empty(mats),
        q.new_empty(mats),
        initial,
    )


@torch.library.custom_op("mlops::kimi_delta_attention_context_bwd", mutates_args=())
def backward(
    dy: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gates: torch.Tensor,
    aqk: torch.Tensor,
    akk: torch.Tensor,
    initial: torch.Tensor,
    cumulative: torch.Tensor,
    chunks: torch.Tensor,
    edges: torch.Tensor,
    size: int,
    name: str,
    backend: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from ...kernels.kda.context import BoundaryStates
    from ...kernels.kda.execution import backward as run

    wy = None
    if backend.startswith("cula."):
        from cula.ops.kda.sm90.bwd_wy_dqkg import chunk_kda_bwd_wy_dqkg_fused

        wy = chunk_kda_bwd_wy_dqkg_fused
    dq, dk, dv, dg, db = run(
        q[None],
        k[None],
        v[None],
        beta[None],
        gates[None],
        aqk[None],
        akk[None],
        dy.contiguous()[None],
        cumulative,
        chunks,
        q.shape[-1] ** -0.5,
        ieee=backend.endswith(".ieee"),
        wy_kernel=wy,
        context=BoundaryStates(edges, _group(name, size)),
        initial=initial,
    )
    return dq[0].to(q), dk[0].to(k), dv[0].to(v), dg[0].float(), db[0].to(beta)


@backward.register_fake
def _fake_backward(
    dy,
    q,
    k,
    v,
    beta,
    gates,
    aqk,
    akk,
    initial,
    cumulative,
    chunks,
    edges,
    size,
    name,
    backend,
):
    return tuple(torch.empty_like(t) for t in (q, k, v, gates, beta))


def _setup(ctx, inputs, output):
    q, k, v, _, beta, cu, chunks, edges, ctx.size, ctx.name, ctx.backend = inputs
    _, gates, aqk, akk, initial = output
    ctx.save_for_backward(q, k, v, beta, gates, aqk, akk, initial, cu, chunks, edges)
    # The residuals never receive gradients. Avoid allocating zero tensors
    # as large as the FP32 gates and both intra-chunk matrices.
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(gates, aqk, akk, initial)


def _autograd(ctx, dy, *_):
    grads = backward(dy, *ctx.saved_tensors, ctx.size, ctx.name, ctx.backend)
    return (*grads, None, None, None, None, None, None)


forward.register_autograd(_autograd, setup_context=_setup)


@flop_formula(forward)
def _flops(q, k, v, g, beta, cumulative, chunks, edges, size, name, backend, **kwargs):
    return costs.kimi_delta_attention(
        q, k, v, g, beta, cumulative, chunks
    ).logical_flops


@flop_formula(backward)
def _bwd_flops(
    dy,
    q,
    k,
    v,
    beta,
    gates,
    aqk,
    akk,
    initial,
    cumulative,
    chunks,
    edges,
    size,
    name,
    backend,
    **kwargs,
):
    return costs.kimi_delta_attention(
        q, k, v, gates, beta, cumulative, chunks, entrypoint="backward"
    ).logical_flops
