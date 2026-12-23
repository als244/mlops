"""Head-parallel attention on equal, contiguous shards of a packed sequence.

The caller owns the process group. Its name is a stable graph input, registered
only on execution workers. Export, fake tracing and backward construction do
not need distributed initialization.
"""

import torch

from .dispatch.costs import CostHints
from .flash_attention import flash_attention
from .providers.builtin.context_parallel import (
    ContextGroup,
    exchange,
    gather,
    shift,
    sum_detached,
)


def initialize(*, name, device, groups, options):
    """Worker resource factory. Process group ownership stays with the caller."""
    return ContextGroup(name, groups["context"])


def exchange_cost(x):
    """Local tensor traffic and temporary bytes, excluding communicator state."""
    size = x.numel() * x.element_size()
    scratch = 0 if x.is_contiguous() else size
    return CostHints(
        logical_flops=0,
        logical_bytes_accessed=2 * size,
        implementation_flops=0,
        implementation_bytes_accessed=2 * (size + scratch),
        workspace_bytes=scratch,
        notes=(f"{size // x.shape[0] * (x.shape[0] - 1)} peer bytes each way",),
    )


def rows_to_heads(x, *, size, name):
    """[local rows, heads, features] to [all rows, local heads, features]."""
    if x.ndim != 3 or size < 2 or x.shape[1] % size:
        raise ValueError("context size must evenly divide the head axis")
    peers = x.unflatten(1, (size, -1)).transpose(0, 1).contiguous()
    return exchange(peers, name).flatten(0, 1)


def heads_to_rows(x, *, size, name):
    """Undo rows_to_heads, preserving the original peer and head order."""
    if x.ndim != 3 or size < 2 or x.shape[0] % size:
        raise ValueError("context size must evenly divide the complete row axis")
    peers = x.unflatten(0, (size, -1)).contiguous()
    return exchange(peers, name).transpose(0, 1).flatten(1, 2)


def exchange_projections(projections, *, size, name):
    """Redistribute several local [rows, channels] projections in one collective.

    Each projection is split separately into equal head-aligned channels.
    The output concatenates the owned channels in original projection order.
    """
    if size < 2 or not projections:
        raise ValueError("expected projections for multiple ranks")
    if any(x.ndim != 2 or x.shape[1] % size for x in projections):
        raise ValueError("context size must evenly divide each projection width")
    peers = torch.cat(
        [x.unflatten(1, (size, -1)).transpose(0, 1) for x in projections], dim=2
    )
    return exchange(peers, name).flatten(0, 1)


def head_slice(weight, rank, *, size):
    """Select this rank's channels, retaining a full-shaped parameter VJP."""
    if weight.shape[0] % size:
        raise ValueError("context size must evenly divide the parameter channels")
    # A one-hot channel mask on these small vectors avoids index_add and
    # atomics in backward. No rank-dependent CPU index during graph replay.
    grouped = weight.unflatten(0, (size, -1))
    owner = torch.arange(size, device=weight.device) == rank
    return torch.where(owner.view(size, *([1] * weight.ndim)), grouped, 0).sum(0)


def context_attention(q, k, v, cu_seqlens, max_seqlen, *, size, name, **kwargs):
    """Apply packed attention with global offsets to contiguous row partitions.

    Keep a complete GQA group on one destination. Pack Q, K and V into one
    exchange. If there are fewer KV heads than ranks, replicate a KV head
    only among its query owners. Autograd sums those uses at the source.
    """
    if size == 1:
        return flash_attention(q, k, v, cu_seqlens, max_seqlen, **kwargs)
    if q.ndim != 3 or k.ndim != 3 or k.shape != v.shape or q.shape[::2] != k.shape[::2]:
        raise ValueError(
            "context attention expects aligned [rows, heads, width] tensors"
        )
    rows, heads, width = q.shape
    kv = k.shape[1]
    if size < 2 or heads % size or heads % kv or (kv % size and size % kv):
        raise ValueError(
            "context ranks must split whole query heads and aligned KV groups"
        )
    if kv < size:
        k = k.repeat_interleave(size // kv, dim=1)
        v = v.repeat_interleave(size // kv, dim=1)
        kv = size
    qh, kh = heads // size, kv // size
    peers = torch.cat(
        [t.unflatten(1, (size, -1)).transpose(0, 1) for t in (q, k, v)], dim=2
    )
    packed = exchange(peers, name).view(size * rows, qh + 2 * kh, width)
    query, key, value = packed.split((qh, kh, kh), dim=1)
    result = flash_attention(query, key, value, cu_seqlens, max_seqlen, **kwargs)
    return heads_to_rows(result, size=size, name=name)


def sum_statistics(x, *, size, name):
    """Sum detached statistics. Differentiable terms remain on their row owners."""
    if x.requires_grad:
        raise ValueError("context statistics must be detached")
    if size == 1:
        return x
    return sum_detached(x, size, name)


def gather_rows(x, *, size, name):
    """Collect rows in packed order, with a sum reduce-scatter in backward."""
    if size == 1:
        return x
    return gather(x, size, name)


def row_collective_cost(x, *, size, scatter=False):
    """Account for read, output, peer traffic and possible input staging."""
    small = x.numel() // size if scatter else x.numel()
    payload = small * x.element_size()
    peer_bytes = payload * (size - 1)
    scratch = 0 if x.is_contiguous() else x.numel() * x.element_size()
    flops = (size - 1) * small if scatter else 0
    return CostHints(
        logical_flops=flops,
        logical_bytes_accessed=payload * (size + 1),
        implementation_flops=flops,
        implementation_bytes_accessed=payload * (size + 1) + 2 * scratch,
        workspace_bytes=scratch,
        notes=(f"{peer_bytes} peer bytes each way",),
    )


def preceding_rows(x, rank, count, *, size, name):
    """Return the preceding physical rows, zero-padded at the pack start.

    Communicate only the suffix of each shard. When a shard is shorter
    than the history, consecutive suffixes already form the full pack.
    The consumer applies its document-local position or EOS reset rule.
    """
    if count < 0 or x.ndim < 1 or x.shape[0] == 0:
        raise ValueError("expected nonempty row shards and nonnegative history")
    if not count:
        return x[:0]
    if count <= x.shape[0] and size > 1:
        source = shift(x[-count:], size, name, False)
        return torch.where(rank > 0, source, 0)
    width = min(count, x.shape[0])
    suffixes = gather_rows(x[-width:], size=size, name=name)
    rows = rank * width + torch.arange(-count, 0, device=x.device)
    # Nonnegative indices are unique. Keep the rank a device tensor so the
    # same exported graph is reusable on all peers.
    prefix = suffixes.index_select(0, rows.clamp_min(0))
    return torch.where((rows >= 0).view(count, *([1] * (x.ndim - 1))), prefix, 0)


def _recurrent_shard(cumulative, rows, rank):
    """Local cumulative lengths plus the two edges and their outer peer ranks.

    Bucket the first and last physical row. A boundary exactly at a cut
    belongs to the new document. Repeated boundaries cover no rows.
    """
    start = rank * rows
    local = (cumulative.long() - start).clamp(0, rows)
    probes = torch.cat((start, start + rows - 1))
    owners = torch.searchsorted(cumulative[1:], probes.to(cumulative.dtype), right=True)
    left = cumulative.index_select(0, owners).long()
    right = cumulative.index_select(0, owners + 1).long()
    first_end = (right[:1] - start).clamp_max(rows)
    last_start = (left[1:] - start).clamp_min(0)
    edges = torch.cat(
        (
            local[:1],
            first_end,
            last_start,
            local[-1:],
            left[:1] // rows,
            (right[1:] - 1) // rows,
        )
    )
    return local, edges, start - left[:1]


def recurrent_convolution(q, k, v, weight, cumulative, rank, *, size, name):
    """Run a local causal convolution, including just the valid preceding taps.

    Return the convolved projections and the local recurrent metadata.
    The same pack can include complete, continuing and empty segments.
    """
    from .causal_conv import causal_conv_silu
    from .sequence_metadata import prepare_packed_sequence_metadata

    local, edges, position = _recurrent_shard(cumulative, q.shape[0], rank)
    cu, chunks = prepare_packed_sequence_metadata(local.diff(), q[:, 0])
    history = weight.shape[-1] - 1
    x = torch.cat((q, k, v), -1)
    if history:
        halo = preceding_rows(x, rank, history, size=size, name=name)
        distance = torch.arange(history, 0, -1, device=x.device)
        x = torch.cat((torch.where((distance <= position)[:, None], halo, 0), x))
        extended = torch.where(local == 0, local, local + history)
        conv_cu, conv_chunks = prepare_packed_sequence_metadata(
            extended.diff(), x[:, 0]
        )
    else:
        conv_cu, conv_chunks = cu, chunks
    y = causal_conv_silu(x, weight, conv_cu, conv_chunks)[history:]
    return y.split((q.shape[1], k.shape[1], v.shape[1]), -1), cu, chunks, edges


def context_kda(q, k, v, g, beta, cumulative, chunks, edges, *, size, name):
    """Local KDA with affine boundary exchange in forward and backward."""
    from .dispatch import resolve_implementation
    from .kda import _validate
    from .providers.fla.context_kda import forward

    _validate(q, k, v, g, beta, cumulative, chunks)
    if (
        size < 2
        or not name
        or q.shape[-1] != 128
        or q.shape != v.shape
        or edges.shape != (6,)
        or edges.device != q.device
        or edges.dtype != torch.int64
    ):
        raise ValueError(
            "context KDA requires a group, matching 128-wide heads and six INT64 edge values"
        )
    provider = resolve_implementation(
        "kimi_delta_attention", q, k, v, g, beta, cumulative, chunks
    )
    return forward(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g.contiguous(),
        beta.contiguous(),
        cumulative.int(),
        chunks.int(),
        edges.contiguous(),
        size,
        name,
        provider.implementation_id,
    )[0]
