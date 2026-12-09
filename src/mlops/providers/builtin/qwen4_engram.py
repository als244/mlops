"""Qwen4 packed n-gram indices and the lexical memory's dilated residual convolution."""

import torch
from torch.nn import functional as F

from ...dispatch.costs import flop_formula


@torch.library.custom_op("mlops::qwen4_ngram_indices", mutates_args=())
def qwen4_ngram_indices(
    tokens: torch.Tensor,
    positions: torch.Tensor,
    multipliers: torch.Tensor,
    sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos: int,
) -> torch.Tensor:
    orders = multipliers.numel() - 1
    if (
        tokens.ndim != 2
        or positions.shape != tokens.shape
        or multipliers.ndim != 1
        or sizes.ndim != 1
        or offsets.shape != sizes.shape
        or orders < 1
        or not sizes.numel()
        or sizes.numel() % orders
        or any(
            a.device != tokens.device or a.dtype not in (torch.int32, torch.int64)
            for a in (tokens, positions, multipliers, sizes, offsets)
        )
    ):
        raise ValueError("invalid packed n-gram tokens, positions or hash buffers")
    if tokens.is_cuda and orders <= 8 and sizes.numel() // orders <= 128:
        from ...kernels.qwen4_engram import hash_indices

        return hash_indices(tokens, positions, multipliers, sizes, offsets, eos)
    heads = sizes.numel() // orders
    tokens = tokens.long()
    mixed = tokens * multipliers[0]
    valid = torch.ones_like(tokens, dtype=torch.bool)
    indices = []
    for lag in range(1, orders + 1):
        prev = F.pad(tokens, (lag, 0), value=eos)[:, : tokens.shape[1]]
        valid = valid & (positions >= lag) & (prev != eos)
        mixed = mixed ^ (torch.where(valid, prev, eos) * multipliers[lag])
        head = slice((lag - 1) * heads, lag * heads)
        indices.append(mixed.unsqueeze(-1) % sizes[head].clamp_min(1) + offsets[head])
    return torch.cat(indices, -1)


@qwen4_ngram_indices.register_fake
def _hash_fake(tokens, positions, multipliers, sizes, offsets, eos):
    return tokens.new_empty((*tokens.shape, sizes.numel()), dtype=torch.int64)


@flop_formula(qwen4_ngram_indices)
def _hash_flops(*args, **kwargs):
    return 0  # All operations use integer indices.


@torch.library.custom_op("mlops::qwen4_ple_conv_fwd", mutates_args=())
def _conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    positions: torch.Tensor,
    residual: torch.Tensor,
    dilation: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    from ...kernels.qwen4_engram import conv

    return conv(x, weight, positions, residual, dilation)


@_conv.register_fake
def _conv_fake(x, weight, positions, residual, dilation):
    return x.new_empty(x.shape), x.new_empty(x.shape)


@torch.library.custom_op("mlops::qwen4_ple_conv_bwd", mutates_args=())
def _conv_bwd(
    grad: torch.Tensor,
    x: torch.Tensor | None,
    weight: torch.Tensor,
    positions: torch.Tensor,
    pre: torch.Tensor,
    dilation: int,
    need_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    from ...kernels.qwen4_engram import conv_backward

    return conv_backward(grad, x, weight, positions, pre, dilation, need_weight)


@_conv_bwd.register_fake
def _conv_bwd_fake(grad, x, weight, positions, pre, dilation, need_weight):
    return grad.new_empty(grad.shape), weight.new_empty(
        weight.shape if need_weight else (0,)
    )


def _setup(ctx, inputs, output):
    x, weight, pos, _, ctx.dilation = inputs
    ctx.save_for_backward(
        x if ctx.needs_input_grad[1] else None, weight, pos, output[1]
    )
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(output[1])


def _vjp(ctx, grad, _):
    dx, dw = _conv_bwd(grad, *ctx.saved_tensors, ctx.dilation, ctx.needs_input_grad[1])
    return dx, dw if ctx.needs_input_grad[1] else None, None, grad, None


_conv.register_autograd(_vjp, setup_context=_setup)


@flop_formula(_conv)
def _conv_flops(x, weight, *args, **kwargs):
    return (2 * weight.shape[-1] + 5) * x.numel()


@flop_formula(_conv_bwd)
def _conv_bwd_flops(grad, x, weight, *args, **kwargs):
    return (9 * weight.shape[-1] + 2) * grad.numel()


def qwen4_ple_conv(x, weight, positions, residual, dilation):
    """Apply packed depthwise causal taps, SiLU and the residual at checkpoint precision."""
    if (
        x.ndim != 3
        or residual.shape != x.shape
        or positions.shape != x.shape[:2]
        or weight.ndim != 2
        or weight.shape[0] != x.shape[-1]
        or not weight.shape[-1]
        or dilation < 1
        or not x.is_floating_point()
        or not weight.is_floating_point()
        or residual.dtype != x.dtype
        or positions.dtype not in (torch.int32, torch.int64)
        or any(v.device != x.device for v in (weight, positions, residual))
    ):
        raise ValueError("invalid packed lexical convolution geometry or precision")
    if (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and weight.shape[-1] <= 8
    ):
        return _conv(x, weight, positions, residual, dilation)[0]
    result = x.float() * weight[:, -1].float()
    for lag in range(1, weight.shape[-1]):
        distance = lag * dilation
        prior = F.pad(x, (0, 0, distance, 0))[:, : x.shape[1]]
        prior = prior * (positions >= distance).unsqueeze(-1)
        result = result + prior.float() * weight[:, -1 - lag].float()
    return residual + F.silu(result.to(x.dtype))
