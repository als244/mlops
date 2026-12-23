"""Packed relative grouped attention with a learned softmax sink."""

import torch
from torch.nn import functional as F

from ...dispatch.costs import flop_formula


def _tiles(tokens, chunk_size, window, device, prefix=0):
    index = torch.arange(tokens + prefix, device=device)
    for i in range(0, tokens, chunk_size):
        j = min(i + chunk_size, tokens)
        left = max(0, i + prefix + 1 - window) if window else 0
        q, k = slice(i, j), slice(left, j + prefix)
        yield q, k, index[q, None] + prefix - index[None, k]


def _probabilities(q, k, profile, sink, positions, distance, window):
    scores = (q @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5
    extent = profile.shape[-1]
    index = distance.clamp(0, extent - 1).expand_as(scores)
    bias = profile.gather(-1, index).masked_fill(
        (distance < 0) | (distance >= extent), 0
    )
    allowed = (distance >= 0) & (distance <= positions[:, None, :, None])
    if window:
        allowed = allowed & (distance < window)
    scores = (scores + bias).masked_fill(~allowed, -torch.inf)
    return torch.cat((scores, sink), -1).float().softmax(-1), allowed


@torch.library.custom_op("mlops::relative_gqa_query_blocks", mutates_args=())
def relative_gqa_query_blocks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    profile: torch.Tensor,
    sink: torch.Tensor,
    positions: torch.Tensor,
    window: int,
    chunk_size: int,
) -> torch.Tensor:
    """Keep all visible keys for each query, including earlier query blocks."""
    _validate(q, k, v, profile, sink, positions, window, chunk_size)
    copies = q.shape[1] // k.shape[1]
    keys = k.repeat_interleave(copies, 1)
    values = v.repeat_interleave(copies, 1)
    output = torch.empty_like(q, memory_format=torch.contiguous_format)
    for rows, cols, distance in _tiles(
        q.shape[2], chunk_size, window, q.device, k.shape[2] - q.shape[2]
    ):
        p, _ = _probabilities(
            q[:, :, rows],
            keys[:, :, cols],
            profile[:, :, rows],
            sink[:, :, rows],
            positions[:, rows],
            distance,
            window,
        )
        output[:, :, rows] = p[..., :-1].to(q.dtype) @ values[:, :, cols]
    return output


@relative_gqa_query_blocks.register_fake
def _fake(q, k, v, profile, sink, positions, window, chunk_size):
    _validate(q, k, v, profile, sink, positions, window, chunk_size)
    return q.new_empty(q.shape)


def _fp32_product(a, b):
    shape = (*a.shape[:2], a.shape[-2], b.shape[-1])
    a, b = a.flatten(0, 1), b.flatten(0, 1)
    if a.is_cuda and a.dtype in (torch.float16, torch.bfloat16):
        return torch.bmm(a, b, out_dtype=torch.float32).reshape(shape)
    return torch.bmm(a.float(), b.float()).reshape(shape)


def _empty_profile_gradient(profile, token_major):
    if not token_major:
        return profile.new_empty(profile.shape)
    # The bias projection consumes one contiguous matrix of [token, head] rows.
    batch, heads, tokens, extent = profile.shape
    return profile.new_empty((batch, tokens, heads, extent)).transpose(1, 2)


@torch.library.custom_op("mlops::relative_gqa_query_blocks_backward", mutates_args=())
def _backward(
    grad: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    profile: torch.Tensor,
    sink: torch.Tensor,
    positions: torch.Tensor,
    window: int,
    chunk_size: int,
    token_major_profile: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    copies = q.shape[1] // k.shape[1]
    keys = k.repeat_interleave(copies, 1)
    values = v.repeat_interleave(copies, 1)
    dq = torch.empty_like(q, memory_format=torch.contiguous_format)
    dp = _empty_profile_gradient(profile, token_major_profile)
    ds = torch.empty_like(sink, memory_format=torch.contiguous_format)
    dk = torch.zeros_like(keys, dtype=torch.float32)
    dv = torch.zeros_like(values, dtype=torch.float32)
    offset = torch.arange(profile.shape[-1], device=q.device)
    for rows, cols, distance in _tiles(
        q.shape[2], chunk_size, window, q.device, k.shape[2] - q.shape[2]
    ):
        qt, kt, vt, go = (
            q[:, :, rows],
            keys[:, :, cols],
            values[:, :, cols],
            grad[:, :, rows],
        )
        p, allowed = _probabilities(
            qt,
            kt,
            profile[:, :, rows],
            sink[:, :, rows],
            positions[:, rows],
            distance,
            window,
        )
        prob_grad = F.pad((go @ vt.transpose(-1, -2)).float(), (0, 1))
        dlogit = torch.ops.aten._softmax_backward_data(
            prob_grad, p, -1, torch.float32
        ).to(q.dtype)
        ds[:, :, rows] = dlogit[..., -1:]
        score_grad = dlogit[..., :-1].masked_fill(~allowed, 0)
        # Each in-range relative distance belongs to exactly one key in a row.
        key = distance[:, :1] - offset
        index = key.clamp(0, kt.shape[2] - 1).expand(*qt.shape[:3], -1)
        dp[:, :, rows] = score_grad.gather(-1, index).masked_fill(
            (key < 0) | (key >= kt.shape[2]), 0
        )
        dot_grad = score_grad * q.shape[-1] ** -0.5
        dq[:, :, rows] = dot_grad @ kt
        dk[:, :, cols] += _fp32_product(dot_grad.transpose(-1, -2), qt)
        dv[:, :, cols] += _fp32_product(p[..., :-1].to(q.dtype).transpose(-1, -2), go)

    def collapse(x):
        return x.to(q.dtype).unflatten(1, (k.shape[1], copies)).sum(2)

    return dq, collapse(dk), collapse(dv), dp, ds


@_backward.register_fake
def _fake_backward(
    grad,
    q,
    k,
    v,
    profile,
    sink,
    positions,
    window,
    chunk_size,
    token_major_profile=False,
):
    return (
        q.new_empty(q.shape),
        k.new_empty(k.shape),
        v.new_empty(v.shape),
        _empty_profile_gradient(profile, token_major_profile),
        sink.new_empty(sink.shape),
    )


def _context(ctx, inputs, output):
    *tensors, ctx.window, ctx.chunk_size = inputs
    ctx.save_for_backward(*tensors)


def _autograd(ctx, grad):
    return (
        *_backward(grad, *ctx.saved_tensors, ctx.window, ctx.chunk_size, True),
        None,
        None,
        None,
    )


relative_gqa_query_blocks.register_autograd(_autograd, setup_context=_context)


def _attention_flops(q, k, window, *, backward=False):
    # Packed resets are data dependent. A single causal sequence per batch
    # row bounds the valid pairs, independent of tiling and kernel replay.
    b, h, t, d = q.shape

    def triangle(n):
        visible = min(window, n) if window else n
        return visible * (visible + 1) // 2 + (n - visible) * visible

    pairs = triangle(k.shape[2]) - triangle(k.shape[2] - t)
    if backward:
        # Regenerate QK and probabilities, then dP, dQ, dK, dV. The sink
        # participates in both softmax passes. Reduce K/V gradients over GQA.
        return b * h * (pairs * (10 * d + 11) + 8 * t) + (
            2 * b * k.shape[2] * (h - k.shape[1]) * d
        )
    # QK and PV, score scale and bias, softmax including the learned sink.
    return b * h * (pairs * (4 * d + 6) + 4 * t)


@flop_formula(relative_gqa_query_blocks)
def _flops(q, k, v, profile, sink, positions, window, chunk_size, out_val=None):
    return _attention_flops(q, k, window)


@flop_formula(_backward)
def _backward_flops(
    grad,
    q,
    k,
    v,
    profile,
    sink,
    positions,
    window,
    chunk_size,
    token_major_profile=False,
    out_val=None,
):
    return _attention_flops(q, k, window, backward=True)


def _fused_supported(q):
    return (
        q.is_cuda
        and q.shape[0] > 0
        and q.shape[2] > 0
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[-1] in (16, 32, 64, 128)
        and torch.cuda.get_device_capability(q.device)[0] >= 8
    )


def _validate(q, k, v, profile, sink, positions, window, chunk_size=None):
    if chunk_size is not None and chunk_size <= 0:
        raise ValueError("query block size must be positive")
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("expected [batch, heads, tokens, width] attention inputs")
    batch, heads, tokens, width = q.shape
    if (
        heads <= 0
        or width <= 0
        or k.shape[1] <= 0
        or heads % k.shape[1]
        or k.shape[0] != batch
        or k.shape[-1] != width
        or not 0 <= k.shape[2] - tokens <= max(0, window - 1)
        or v.shape != k.shape
        or profile.ndim != 4
        or profile.shape[:3] != q.shape[:3]
        or profile.shape[3] <= 0
        or sink.shape != (*q.shape[:3], 1)
        or positions.shape != (batch, tokens)
        or positions.dtype not in (torch.int32, torch.int64)
        or window < 0
    ):
        raise ValueError("incompatible relative attention geometry or positions")
    if (
        positions.device != q.device
        or not q.is_floating_point()
        or any(
            x.dtype != q.dtype or x.device != q.device for x in (k, v, profile, sink)
        )
    ):
        raise ValueError(
            "relative attention tensors require matching device and floating dtype"
        )


@torch.library.custom_op("mlops::relative_gqa_fused", mutates_args=())
def relative_gqa_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    profile: torch.Tensor,
    sink: torch.Tensor,
    positions: torch.Tensor,
    window: int,
) -> torch.Tensor:
    """Apply packed causal attention with a per-query bias profile and sink."""
    _validate(q, k, v, profile, sink, positions, window)
    if not _fused_supported(q):
        return relative_gqa_query_blocks(q, k, v, profile, sink, positions, window, 128)
    from ...kernels.relative_attention import attention

    return attention(q, k, v, profile, sink, positions, window)


@relative_gqa_fused.register_fake
def _fused_fake(q, k, v, profile, sink, positions, window):
    _validate(q, k, v, profile, sink, positions, window)
    return q.new_empty(q.shape)


@torch.library.custom_op("mlops::relative_gqa_fused_backward", mutates_args=())
def _fused_backward(
    grad: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    profile: torch.Tensor,
    sink: torch.Tensor,
    positions: torch.Tensor,
    window: int,
    token_major_profile: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _validate(q, k, v, profile, sink, positions, window)
    if grad.shape != q.shape or grad.dtype != q.dtype or grad.device != q.device:
        raise ValueError("relative attention cotangent must match the output")
    if not _fused_supported(q):
        return _backward(
            grad, q, k, v, profile, sink, positions, window, 128, token_major_profile
        )
    from ...kernels.relative_attention import attention

    return attention(
        q, k, v, profile, sink, positions, window, grad, token_major_profile
    )


@_fused_backward.register_fake
def _fused_backward_fake(
    grad, q, k, v, profile, sink, positions, window, token_major_profile=False
):
    return _fake_backward(
        grad, q, k, v, profile, sink, positions, window, 128, token_major_profile
    )


def _fused_context(ctx, inputs, output):
    *tensors, ctx.window = inputs
    ctx.save_for_backward(*tensors)


def _fused_autograd(ctx, grad):
    return (*_fused_backward(grad, *ctx.saved_tensors, ctx.window, True), None, None)


relative_gqa_fused.register_autograd(_fused_autograd, setup_context=_fused_context)


@flop_formula(relative_gqa_fused)
def _fused_flops(q, k, v, profile, sink, positions, window, out_val=None):
    return _attention_flops(q, k, window)


@flop_formula(_fused_backward)
def _fused_backward_flops(
    grad,
    q,
    k,
    v,
    profile,
    sink,
    positions,
    window,
    token_major_profile=False,
    out_val=None,
):
    return _attention_flops(q, k, window, backward=True)
