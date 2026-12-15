"""Reduce shared-outer LoRA rows in token order over the mapped MoonEP buffer."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@triton.jit
def _row_offset(dst, rows: tl.constexpr, pitch: tl.constexpr, width: tl.constexpr):
    # Negative entries are the duplicate rows normally consumed by the
    # combine prologue. Here every route still owns its unweighted row.
    slot = tl.where(dst < 0, -dst - 1, dst)
    return (slot // rows).to(tl.int64) * pitch + (slot % rows).to(tl.int64) * width


@triton.jit
def _gather_expert_rows(
    X,
    P,
    DST,
    OUT,
    ROWS: tl.constexpr,
    PITCH: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUP: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    for tile in tl.static_range(tl.cdiv(H, BLOCK)):
        col = tile * BLOCK + tl.arange(0, BLOCK)
        acc = tl.zeros([BLOCK], tl.float32)
        # Use the local SonicMoE gather's tiled FP32 reduction. Keeping the
        # route dimension small bounds the register cost for larger top-k.
        for group in tl.range(tl.cdiv(K, GROUP)):
            k = group * GROUP + tl.arange(0, GROUP)
            route = token * K + k
            dst = tl.load(DST + route, mask=k < K, other=0)
            row = _row_offset(dst, ROWS, PITCH, H)
            x = tl.load(
                X + row[:, None] + col[None, :],
                mask=(k[:, None] < K) & (col[None, :] < H),
                other=0.0,
            ).to(tl.float32)
            if P is None:
                # SwiGLU backward already multiplied by the routing scores.
                acc += tl.sum(x, axis=0)
            else:
                p = tl.load(P + route, mask=k < K, other=0.0).to(tl.float32)
                acc += tl.sum(x * p[:, None], axis=0)
        tl.store(OUT + token * H + col, acc, mask=col < H)


@triton.jit
def _gather_rank_rows(
    X,
    P,
    DST,
    OUT,
    ROWS: tl.constexpr,
    PITCH: tl.constexpr,
    N,
    R: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Narrow rank vectors use the sequential FMA loop of moe_dispatch.combine.
    token = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = (token[:, None] < N) & (col[None, :] < R)
    acc = tl.zeros([32, BLOCK], tl.float32)
    for k in range(K):
        route = token * K + k
        dst = tl.load(DST + route, mask=token < N, other=0)
        row = _row_offset(dst, ROWS, PITCH, R)
        x = tl.load(X + row[:, None] + col[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        if P is None:
            acc += x
        else:
            p = tl.load(P + route, mask=token < N, other=0.0).to(tl.float32)
            acc += x * p[:, None]
    tl.store(OUT + token[:, None] * R + col[None, :], acc, mask=mask)


@triton.jit
def _gather_score_gradients(
    META, DST, OUT, N, ROWS: tl.constexpr, PITCH: tl.constexpr, BLOCK: tl.constexpr
):
    # Unlike the activation, every individual route has its own scalar gradient.
    route = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    dst = tl.load(DST + route, mask=route < N, other=0)
    offset = _row_offset(dst, ROWS, PITCH, 1)
    value = tl.load(META + offset, mask=route < N, other=0)
    tl.store(OUT + route, value, mask=route < N)


@dataclass
class SharedProjection:
    """Expert rows for the down projection or the gate/up input gradient."""

    base: torch.Tensor
    low: torch.Tensor
    outer: torch.Tensor
    scale: float

    def combine(self, streams, chunk, rank_sync, *, probabilities=None, dp=None):
        ctx = chunk.buffer._require_ctx()
        slot = ctx["hidden_buf_local"]
        n, k = ctx["S"], ctx["K"]
        h, rank = self.base.shape[1], self.low.shape[1]
        phase = "bwd" if dp is not None else "fwd"
        scores = None if dp is not None else probabilities.narrow(0, chunk.index * n, n)
        output_p = None
        streams.record(self)
        with streams.range(
            f"{phase}.{chunk.index}.combine_prepare", communication=True
        ):
            if self.base.data_ptr() != slot.data_ptr():
                slot.copy_(self.base)
            out = self.base.new_empty((n, h))
            low = self.low.new_empty((n, rank))
            if dp is not None:
                ctx["weights_buf_local"].copy_(dp.view(torch.int32))
                output_p = dp.new_empty((n, k))
            streams.record((out, low, output_p))
            ready = streams.comm.record_event()
        streams.transfer.wait_event(ready)
        with streams.bulk(f"{phase}.{chunk.index}.combine_transfer"):
            # Rank boundaries in the mapping include VMM padding. The route
            # IDs instead index unpadded rows, even for compact rank vectors.
            buf, rows = ctx["hidden_buf"], ctx["NvS"]
            pitch = ctx["NvS_padded"] * ctx["H"]
            dst = chunk.plan.dst
            rank_sync(ctx)
            _gather_expert_rows[(n,)](
                buf,
                scores,
                dst,
                out,
                rows,
                pitch,
                h,
                k,
                min(2048, triton.next_power_of_2(h)),
                4,
                num_warps=8,
                num_stages=4,
            )
            if dp is not None:
                # The metadata region has its own VMM pitch, in 32-bit words.
                _gather_score_gradients[(triton.cdiv(n * k, 256),)](
                    ctx["meta_buf"].view(-1)[ctx["WEIGHTS_OFF"] :],
                    dst,
                    output_p.view(torch.int32),
                    n * k,
                    rows,
                    ctx["meta_chunk_padded"],
                    256,
                )
            # Each gather needs a publish and a release barrier. Wait for all
            # base readers before staging the narrower rows in the same slot.
            rank_sync(ctx)
            slot.view(-1)[: self.low.numel()].copy_(self.low.view(-1))
            rank_sync(ctx)
            _gather_rank_rows[(triton.cdiv(n, 32), triton.cdiv(rank, 128))](
                buf, scores, dst, low, rows, pitch, n, rank, k, 128
            )
            rank_sync(ctx)
            released = streams.transfer.record_event()
        return (SharedProjection(out, low, self.outer, self.scale), output_p), released

    @staticmethod
    def project(chunks):
        # The scheduler has joined all transfer streams. Issue one GEMM on
        # the compute stream, where the caller already owns a BLAS workspace.
        first = chunks[0]
        if len(chunks) == 1:
            out, low = first.base, first.low
        else:
            out = torch.cat([chunk.base for chunk in chunks])
            low = torch.cat([chunk.low for chunk in chunks])
        b = first.outer if first.scale == 1 else first.outer * first.scale
        return out.addmm_(low, b.T), low
