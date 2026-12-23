"""Grouped-query attention over explicitly selected causal blocks of keys."""

import torch

from ...dispatch.costs import flop_formula
from .context_parallel import query_start


def _validate(q, k, v, starts, block_size, context):
    if (
        q.ndim != 4
        or k.ndim != 4
        or k.shape != v.shape
        or q.shape[0] != k.shape[0]
        or (not context and q.shape[1] != k.shape[1])
        or q.shape[-1] != k.shape[-1]
        or q.shape[2] == 0
        or q.shape[-1] == 0
        or k.shape[2] == 0
        or q.shape[2] % k.shape[2]
        or starts.ndim != 3
        or starts.shape[:2] != q.shape[:2]
        or block_size < 1
    ):
        raise ValueError(
            "expected [batch, tokens, heads, width] Q/K/V and [batch, tokens, blocks] starts"
        )
    if (
        not q.is_floating_point()
        or q.dtype != k.dtype
        or q.dtype != v.dtype
        or starts.dtype not in (torch.int32, torch.int64)
        or any(x.device != q.device for x in (k, v, starts))
    ):
        raise ValueError(
            "query, keys, values and integer block starts must share a device"
        )


@torch.library.custom_op("mlops::selected_block_gqa_fwd", mutates_args=())
def _fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    starts: torch.Tensor,
    block_size: int,
    context: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    from ...kernels.selected_attention import apply

    return apply(
        q, k, v, starts, block_size, origin=query_start(context, q.shape[1], k.shape[1])
    )


@_fwd.register_fake
def _fwd_fake(q, k, v, starts, block_size, context=""):
    return torch.empty_like(q), q.new_empty(q.shape[:-1], dtype=torch.float32)


@torch.library.custom_op("mlops::selected_block_gqa_bwd", mutates_args=())
def _bwd(
    grad: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    starts: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    block_size: int,
    context: str = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from ...kernels.selected_attention import apply

    return apply(
        q,
        k,
        v,
        starts,
        block_size,
        grad=grad.contiguous(),
        out=out,
        lse=lse,
        origin=query_start(context, q.shape[1], k.shape[1]),
    )


@torch.library.custom_op("mlops::selected_block_gqa_grouped_bwd", mutates_args=())
def _grouped_bwd(
    grad: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    starts: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    block_size: int,
    direct_jobs: bool = False,
    context: str = "",
    key_ordered: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Device choice belongs inside the op so graph capture can run on a CPU host.
    if torch.cuda.get_device_capability(q.device) not in ((8, 6), (9, 0), (12, 0)):
        from ...kernels.selected_attention import apply

        return apply(
            q,
            k,
            v,
            starts,
            block_size,
            grad=grad.contiguous(),
            out=out,
            lse=lse,
            origin=query_start(context, q.shape[1], k.shape[1]),
        )
    from ...kernels.selected_attention_backward import grouped_backward

    return grouped_backward(
        q,
        k,
        v,
        starts,
        out,
        lse,
        grad.contiguous(),
        block_size,
        direct_jobs=direct_jobs,
        key_ordered=key_ordered,
        origin=query_start(context, q.shape[1], k.shape[1]),
    )


@_grouped_bwd.register_fake
@_bwd.register_fake
def _bwd_fake(
    grad,
    q,
    k,
    v,
    starts,
    out,
    lse,
    block_size,
    direct_jobs=False,
    context="",
    key_ordered=False,
):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _ctx(ctx, inputs, output):
    q, k, v, starts, ctx.block_size, ctx.context = inputs
    ctx.save_for_backward(q, k, v, starts, *output)
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(output[1])


def _autograd(ctx, grad, _lse):
    q, k, v, starts, out, lse = ctx.saved_tensors
    # A separate operator gives archived graphs their original scratch layout.
    grouped = (
        q.dtype == torch.bfloat16
        and q.shape[1] >= 4096
        and q.shape[2:] == (16, 256)
        and k.shape[2] == 2
        and starts.shape[-1] == 513
        and ctx.block_size == 4
    )
    args = grad, q, k, v, starts, out, lse, ctx.block_size
    if grouped:
        # Large key banks benefit from collecting more contributions per
        # KV job. Record the workspace choice in the captured graph. Older
        # graphs omit the argument and retain their original allocation.
        key_ordered = q.shape[1] >= 32768 and k.shape[1] >= 131072
        derivatives = _grouped_bwd(*args, True, ctx.context, key_ordered)
    else:
        derivatives = _bwd(*args, ctx.context)
    return (*derivatives, None, None, None)


_fwd.register_autograd(_autograd, setup_context=_ctx)


@flop_formula(_fwd)
def _forward_flops(q, k, v, starts, block_size, context="", out_val=None):
    return 4 * q.numel() * starts.shape[-1] * block_size


@flop_formula(_bwd, _grouped_bwd)
def _backward_flops(
    grad,
    q,
    k,
    v,
    starts,
    out,
    lse,
    block_size,
    direct_jobs=False,
    context="",
    key_ordered=False,
    out_val=None,
):
    return 10 * q.numel() * starts.shape[-1] * block_size


def selected_block_attention(q, k, v, starts, block_size, *, context=""):
    """Attend to each selected block starting at a physical token index.

    Each query sees keys through its own position. A start of -1 denotes an
    unused slot. Block selection owns packed-sequence boundaries. Keys and
    values have one head per query group. Empty selections produce zero.
    """
    _validate(q, k, v, starts, block_size, context)
    if (
        q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[-1] in (16, 32, 64, 128, 256)
        and q.shape[2] // k.shape[2] <= 32
        and q.shape[0]
        and q.shape[1]
    ):
        return _fwd(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            starts.contiguous(),
            block_size,
            context,
        )[0]
    batch, tokens, heads, width = q.shape
    row = torch.arange(tokens, device=q.device) + query_start(
        context, tokens, k.shape[1]
    )
    lane = torch.arange(block_size, device=q.device)
    b = torch.arange(batch, device=q.device)[:, None, None]
    # Bound gather scratch for the eager reference implementation.
    chunks = []
    for start in range(0, tokens, 32):
        span = slice(start, start + 32)
        group = starts[:, span].long()
        cols = group.unsqueeze(-1) + lane
        valid = ((group.unsqueeze(-1) >= 0) & (cols <= row[span, None, None])).flatten(
            -2
        )
        cols = cols.flatten(-2).clamp(0, k.shape[1] - 1)
        queries = q[:, span].unflatten(2, (k.shape[2], heads // k.shape[2]))
        logits = torch.einsum("bthnd,btkhd->bthnk", queries, k[b, cols]) * width**-0.5
        valid = valid[:, :, None, None, :]
        logits = logits.float().masked_fill(~valid, -torch.inf)
        probs = torch.softmax(
            torch.where(valid.any(-1, keepdim=True), logits, 0.0), -1
        ).masked_fill(~valid, 0.0)
        chunks.append(
            torch.einsum("bthnk,btkhd->bthnd", probs.to(v.dtype), v[b, cols]).flatten(
                2, 3
            )
        )
    return torch.cat(chunks, dim=1) if chunks else q + (k.sum() + v.sum()) * 0.0


def _select(
    q,
    pooled,
    ends,
    positions,
    block_size,
    budget,
    *,
    fused,
    physical_blocks=False,
    origin=0,
    wide_scores=False,
):
    batch, tokens, _, _ = q.shape
    pools = pooled.shape[1]
    keep = min(budget // block_size, pools)
    selected = torch.empty(
        (batch, tokens, keep + 1), dtype=torch.int32, device=q.device
    )
    if not tokens or not batch:
        return selected
    pooled = pooled.contiguous()
    ends = ends.contiguous()
    positions = positions.contiguous()
    if fused and pools:
        from ...kernels.selected_attention import select_block_starts

        return select_block_starts(
            q,
            pooled,
            ends,
            positions,
            block_size,
            selected,
            physical_blocks=physical_blocks,
            origin=origin,
            wide_scores=wide_scores,
        )
    # Bound score and ranking scratch independently of sequence length.
    per_pass = max(1, min(256, (1 << 20) // max(pools, 1)))
    token = torch.arange(tokens, device=q.device) + origin
    tie = torch.arange(pools - 1, -1, -1, device=q.device, dtype=torch.int64)
    for b in range(batch):
        for first in range(0, tokens, per_pass):
            span = slice(first, first + per_pass)
            pos = positions[b, span]
            idx = token[span]
            if keep:
                dots = torch.einsum(
                    "thd,gd->thg", q[b, span].float(), pooled[b].float()
                )
                scores = dots.relu().sum(1)
                valid = (ends[b] >= (idx - pos + block_size - 1)[:, None]) & (
                    ends[b] <= idx[:, None]
                )
                scores = scores.masked_fill(~valid, -torch.inf)
                # Nonnegative scores have monotonically increasing float bits.
                # The low bits resolve equal scores in physical-group order.
                ranked = (scores.contiguous().view(torch.int32).long() << 32) | tie
                _, indices = ranked.topk(keep, dim=-1)
                starts = ends[b][indices] - block_size + 1
                selected[b, span, :keep] = starts.masked_fill(
                    ~scores.gather(-1, indices).isfinite(), -1
                )
            selected[b, span, -1] = idx + 1 - (pos + 1) % block_size
    return selected


@torch.library.custom_op("mlops::select_compressed_blocks", mutates_args=())
def select_compressed_blocks(
    q: torch.Tensor,
    pooled: torch.Tensor,
    ends: torch.Tensor,
    positions: torch.Tensor,
    block_size: int,
    budget: int,
    physical_blocks: bool = False,
    context: str = "",
    wide_scores: bool = False,
) -> torch.Tensor:
    """Select scored complete blocks within each packed sequence and its causal tail."""
    if (
        q.ndim != 4
        or pooled.ndim != 3
        or q.shape[0] != pooled.shape[0]
        or q.shape[-1] != pooled.shape[-1]
        or ends.shape != pooled.shape[:2]
        or positions.shape != q.shape[:2]
        or block_size < 1
        or budget < block_size
        or budget % block_size
        or any(t.device != q.device for t in (pooled, ends, positions))
        or pooled.dtype != q.dtype
        or any(t.dtype not in (torch.int32, torch.int64) for t in (ends, positions))
    ):
        raise ValueError(
            "incompatible pooled key, position or block selection geometry"
        )
    fused = (
        q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and 0 < q.shape[-1] <= 256
    )
    return _select(
        q,
        pooled,
        ends,
        positions,
        block_size,
        budget,
        fused=fused,
        origin=query_start(context, q.shape[1]),
        physical_blocks=physical_blocks,
        wide_scores=wide_scores,
    )


@select_compressed_blocks.register_fake
def _select_fake(
    q,
    pooled,
    ends,
    positions,
    block_size,
    budget,
    physical_blocks=False,
    context="",
    wide_scores=False,
):
    return q.new_empty(
        (*q.shape[:2], min(budget // block_size, pooled.shape[1]) + 1),
        dtype=torch.int32,
    )


@flop_formula(select_compressed_blocks)
def _selection_flops(
    q,
    pooled,
    ends,
    positions,
    block_size,
    budget,
    physical_blocks=False,
    context="",
    wide_scores=False,
    out_val=None,
):
    return 2 * q.numel() * pooled.shape[1]


# Selection is a discrete forward decision. The log normalizer is compact
# state for that exact decision. A graph-pair policy can additionally retain
# the attended values when eliminating the complete forward replay pays off.
torch.ops.mlops.select_compressed_blocks.default.retain_for_backward = True
torch.ops.mlops.selected_block_gqa_fwd.default.retain_output_indices_for_backward = (1,)
