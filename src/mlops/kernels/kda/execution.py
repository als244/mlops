"""FLA composition with its default arithmetic and opt-in IEEE intra-chunk dots.

Based on FLA 0.5.2 chunk_bwd.py and chunk_intra.py (MIT license).
Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li.
See FLA_LICENSE and docs/KERNELS.md.

Numerical kernels come from FLA; the isolated intra-chunk copy explicitly
accepts an explicit dot-precision choice. No process-wide precision settings or installed files
are changed. Packed KDA uses equal query/value head counts. A chronological shard may
receive one initial state and one terminal state gradient from its peers.
"""

import torch
import triton
import triton.language as tl

from .state import backward as state_backward
from .state import forward as state_forward


@triton.jit
def _define_unused_triangle(A, cumulative, chunks, H: tl.constexpr):
    """FLA leaves the unused upper Aqk blocks unwritten; define op outputs."""
    chunk = tl.program_id(0)
    head = tl.program_id(1)
    sequence = tl.load(chunks + 2 * chunk)
    local_chunk = tl.load(chunks + 2 * chunk + 1)
    begin = tl.load(cumulative + sequence)
    end = tl.load(cumulative + sequence + 1)
    row = tl.arange(0, 64)
    column = tl.arange(0, 64)
    token = begin + local_chunk * 64 + row
    offset = (token[:, None] * H + head) * 64 + column[None, :]
    mask = (token[:, None] < end) & (column[None, :] > row[:, None])
    tl.store(A + offset, 0, mask)


def _intra(q, k, gates, beta, daqk, dakk, dq, dk, dbeta, dg, cumulative, chunks, ieee):
    from .intra import (
        DEFAULT_DOT_PRECISION,
        IS_GATHER_SUPPORTED,
        chunk_kda_bwd_kernel_intra,
    )

    batch, tokens, heads, width = k.shape
    chunk_size, subchunk_size = 64, 16
    tile_width = min(32, triton.next_power_of_2(width))
    subchunks = chunk_size // subchunk_size
    width_tiles = triton.cdiv(width, tile_width)
    # Preserve FP32 accumulation, but store at the public gradient dtype:
    # the same one rounding as an FP32 result converted with .to(q/k).
    dq_out = torch.empty_like(q)
    dk_out = torch.empty_like(k)
    dbeta_parts = beta.new_empty(width_tiles, *beta.shape, dtype=torch.float32)
    dg_out = torch.empty_like(dg, dtype=torch.float32)
    chunk_kda_bwd_kernel_intra[(width_tiles * subchunks, len(chunks), batch * heads)](
        q=q,
        k=k,
        g=gates,
        beta=beta,
        dAqk=daqk,
        dAkk=dakk,
        dq=dq,
        dq2=dq_out,
        dk=dk,
        dk2=dk_out,
        dg=dg,
        dg2=dg_out,
        db=dbeta_parts,
        cu_seqlens=cumulative,
        chunk_indices=chunks,
        B=batch,
        T=tokens,
        H=heads,
        HV=heads,
        K=width,
        BT=chunk_size,
        BC=subchunk_size,
        BK=tile_width,
        NC=subchunks,
        SAFE_GATE=True,
        USE_GATHER=IS_GATHER_SUPPORTED,
        DOT_PRECISION="ieee" if ieee else DEFAULT_DOT_PRECISION,
    )
    return dq_out, dk_out, dbeta_parts.sum(0).add_(dbeta), dg_out


def _wy_input(x):
    """cuLA compiles compact data operands with 128-byte base alignment.

    A contiguous slice can still start partway through a cache line, e.g.
    a per-head beta vector on an odd shard. This runs inside the opaque
    CUDA operator and only examines the address, never the tensor values.
    """
    return (
        x if x.data_ptr() % 128 == 0 else x.clone(memory_format=torch.contiguous_format)
    )


def backward(
    q,
    k,
    v,
    beta,
    gates,
    aqk,
    akk,
    dy,
    cumulative,
    chunks,
    scale,
    *,
    ieee=False,
    wy_kernel=None,
    recompute_intra=False,
    context=None,
    initial=None,
):
    """Return dq, dk, dv, dGate, dBeta, preserving upstream storage dtypes."""
    from fla.ops.kda.chunk_bwd import (
        chunk_kda_bwd_dAv,
        chunk_kda_bwd_wy_dqkg_fused,
    )
    from fla.ops.kda.wy_fast import recompute_w_u_fwd
    from fla.ops.utils import chunk_local_cumsum

    metadata = {"cu_seqlens": cumulative, "chunk_indices": chunks}
    if recompute_intra:
        from .intra import chunk_kda_fwd_intra

        w, u, qg, kg, aqk, akk = chunk_kda_fwd_intra(
            q=q,
            k=k,
            v=v,
            gk=gates,
            beta=beta,
            scale=scale,
            chunk_size=64,
            safe_gate=True,
            disable_recompute=True,
            ieee=ieee,
            **metadata,
        )
    else:
        w, u, qg, kg = recompute_w_u_fwd(
            q=q, k=k, v=v, beta=beta, A=akk, gk=gates, **metadata
        )
    edge = None if context is None else (context.first, initial)
    h, v_new = state_forward(kg, w, u, gates, cumulative, chunks, boundary=edge)
    # These tensors span the complete sequence. Drop each private reference
    # after its final consumer so later kernels can reuse its allocation.
    del u
    daqk, dv = chunk_kda_bwd_dAv(
        q=q, k=k, v=v_new, do=dy, A=aqk, scale=scale, chunk_size=64, **metadata
    )
    del aqk
    edge = None
    if context is not None:
        edge = context.last, context.backward(qg, kg, w, gates, dy, dv, scale)
    dh, dv = state_backward(
        qg, kg, w, gates, dy, dv, cumulative, chunks, scale, boundary=edge
    )
    del qg, kg, w, edge
    wy_layout = {}
    if wy_kernel is None:
        wy_kernel = chunk_kda_bwd_wy_dqkg_fused
        wy_layout["state_v_first"] = False
    else:
        q, k, v = _wy_input(q), _wy_input(k), _wy_input(v)
        beta, dy = _wy_input(beta), _wy_input(dy)
    dq, dk, dv, dbeta, dg, dakk = wy_kernel(
        q=q,
        k=k,
        v=v,
        v_new=v_new,
        g=gates,
        beta=beta,
        A=akk,
        h=h,
        do=dy,
        dh=dh,
        dv=dv,
        scale=scale,
        chunk_size=64,
        **wy_layout,
        **metadata,
    )
    del h, dh, v_new, akk
    dq, dk, dbeta, dg = _intra(
        q, k, gates, beta, daqk, dakk, dq, dk, dbeta, dg, cumulative, chunks, ieee
    )
    del daqk, dakk
    dg = chunk_local_cumsum(dg, chunk_size=64, reverse=True, **metadata)
    return dq, dk, dv, dg, dbeta


def forward(q, k, v, g, beta, cumulative, chunks, scale, *, ieee=False, context=None):
    """Packed KDA using FP32 gates and the selected intra-chunk dot precision."""
    from fla.ops.gla.chunk import chunk_gla_fwd_o_gk
    from fla.ops.utils import chunk_local_cumsum
    from fla.ops.utils.constant import RCP_LN2

    from .intra import chunk_kda_fwd_intra

    metadata = {"cu_seqlens": cumulative, "chunk_indices": chunks}
    gates = chunk_local_cumsum(g=g, scale=RCP_LN2, chunk_size=64, **metadata)
    w, u, _qg, kg, aqk, akk = chunk_kda_fwd_intra(
        q=q,
        k=k,
        v=v,
        gk=gates,
        beta=beta,
        scale=scale,
        chunk_size=64,
        safe_gate=True,
        disable_recompute=False,
        ieee=ieee,
        **metadata,
    )
    edge = None
    if context is not None:
        initial = context.forward(kg, w, u, gates)
        edge = context.first, initial
    h, v_new = state_forward(kg, w, u, gates, cumulative, chunks, boundary=edge)
    output = chunk_gla_fwd_o_gk(
        q=q,
        v=v_new,
        g=gates,
        A=aqk,
        h=h,
        scale=scale,
        chunk_size=64,
        state_v_first=False,
        **metadata,
    )
    if context is not None:
        return output, gates, aqk, akk, initial
    return output, gates, aqk, akk
