"""Reduce expert rows in token-slot order for local and mapped expert buffers."""

import triton
import triton.language as tl


@triton.jit
def mapped_row_offset(
    dst, rows: tl.constexpr, pitch: tl.constexpr, width: tl.constexpr
):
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
        # The route groups determine the FP32 addition order. Independent
        # tuning of GROUP can change the next layer's top-k decisions.
        for group in tl.range(tl.cdiv(K, GROUP)):
            k = group * GROUP + tl.arange(0, GROUP)
            route = token * K + k
            dst = tl.load(DST + route, mask=k < K, other=0)
            if ROWS is None:
                row = dst.to(tl.int64) * H
            else:
                row = mapped_row_offset(dst, ROWS, PITCH, H)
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


def reduce_expert_rows(
    source, reverse, out, top_k, *, scores=None, rank_rows=None, rank_pitch=None
):
    """Sum contiguous expert rows into an existing [tokens, hidden] destination.

    Each token has top_k consecutive entries in reverse and, for a weighted
    forward, scores. For a mapped source, rank_rows counts unpadded rows and
    rank_pitch is the distance between ranks in elements. In backward the
    input derivatives already include the route weights.
    """
    # Both providers flatten their activations before the projections. Keep
    # this internal layout fixed as Triton can vectorize a strided store and
    # its preceding FP32 reduction differently.
    if not out.is_contiguous() or not source.is_contiguous():
        raise ValueError("expert reduction requires contiguous row buffers")
    tokens, width = out.shape
    block = min(2048, triton.next_power_of_2(width))
    _gather_expert_rows[(tokens,)](
        source,
        scores,
        reverse,
        out,
        rank_rows,
        rank_pitch,
        width,
        top_k,
        block,
        4,
        num_warps=max(1, block // 256),
        num_stages=4,
    )
