"""Rotary compositions for packed image encoders and multimodal decoders."""

import torch

from .flash_attention import flash_attention


def interleaved_rope_tables(
    cosine: torch.Tensor,
    sine: torch.Tensor,
    positions: torch.Tensor,
    sections: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select a time, height or width coordinate for each frequency pair.

    The input tables have repeated halves. ``positions`` is [3, rows] in
    temporal, vertical, horizontal order. Coordinates must be within the
    table. The result is indexed by physical row, including in packed data.
    """
    if (
        cosine.ndim != 2
        or cosine.shape != sine.shape
        or cosine.shape[1] != 2 * sum(sections)
    ):
        raise ValueError("rotary table width must match twice the sum of the sections")
    if (
        positions.ndim != 2
        or positions.shape[0] != 3
        or positions.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("expected three rows of integer coordinates")
    t, h, w = sections
    if min(sections) < 0 or not t >= h >= w or t - w > 1:
        raise ValueError("expected interleaved sections in time, height, width order")
    freq = torch.arange(sum(sections), device=positions.device)
    index = positions[freq % 3].T

    def select(table):
        half = table[index, freq]
        return torch.cat((half, half), dim=-1)

    return select(cosine), select(sine)


def _rotate(x, cos, sin, pairwise):
    if pairwise:
        a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    else:
        a, b = x.float().chunk(2, dim=-1)
    left, right = a * cos - b * sin, b * cos + a * sin
    if pairwise:
        return torch.stack((left, right), dim=-1).flatten(-2).to(x.dtype)
    return torch.cat((left, right), dim=-1).to(x.dtype)


def vision_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cosine: torch.Tensor,
    sine: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    *,
    pairwise: bool = False,
) -> torch.Tensor:
    """Bidirectional attention within images with FP32 rotary arithmetic.

    Q, K and V have shape [patches, heads, width]. Pass one phase per
    channel pair in [patches, width/2] and cumulative lengths including
    any class tokens. ``pairwise`` rotates adjacent channels instead of
    corresponding channels in the two halves. All operations trace through
    PyTorch and use the existing variable-length attention provider.
    """
    if q.ndim != 3 or q.shape != k.shape or q.shape != v.shape or q.shape[-1] % 2:
        raise ValueError("expected equal rank-three QKV with even head width")
    if cosine.shape != (q.shape[0], q.shape[-1] // 2) or cosine.shape != sine.shape:
        raise ValueError("expected one rotary phase per patch and channel pair")
    cos, sin = cosine.float()[:, None, :], sine.float()[:, None, :]
    return flash_attention(
        _rotate(q, cos, sin, pairwise),
        _rotate(k, cos, sin, pairwise),
        v,
        cu_seqlens,
        max_seqlen,
        causal=False,
    )
