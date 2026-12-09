"""Model-facing embedding semantic façade."""

from __future__ import annotations

import torch

from .dispatch import resolve_implementation


def embedding(tokens: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Look up ``tokens[*]`` in ``weight[V, D]`` and return ``[* , D]``."""
    implementation = resolve_implementation(
        "embedding", tokens, weight, surface="semantic"
    )
    return implementation.apply(tokens, weight)


__all__ = ["embedding", "scaled_fp8_embedding"]


@torch.library.custom_op("mlops::scaled_fp8_embedding", mutates_args=())
def scaled_fp8_embedding(
    tokens: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Gather a frozen E4M3 table and apply a shared dequantization scale."""
    if tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("embedding indices must be int32 or int64")
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn or scale.numel() != 1:
        raise ValueError("expected an E4M3 table and a single scale")
    if not weight.is_contiguous() or not scale.is_floating_point():
        raise ValueError("expected contiguous embedding rows and a floating scale")
    if not tokens.is_cuda:
        raw = (
            weight.view(torch.uint8)
            .index_select(0, tokens.reshape(-1))
            .view(weight.dtype)
        )
        return (raw.to(scale.dtype) * scale.reshape(())).reshape(
            *tokens.shape, weight.shape[1]
        )
    import triton

    from .kernels.scaled_embedding import _scaled_fp8_embedding

    out = scale.new_empty((*tokens.shape, weight.shape[1]), device=tokens.device)
    if out.numel():
        _scaled_fp8_embedding[(triton.cdiv(out.numel(), 256),)](
            tokens.contiguous(),
            weight.view(torch.uint8),
            scale,
            out,
            tokens.numel(),
            weight.shape[0],
            weight.shape[1],
            torch.cuda.get_device_capability(tokens.device) >= (8, 9),
            256,
        )
    return out


@scaled_fp8_embedding.register_fake
def _scaled_fake(tokens, weight, scale):
    return tokens.new_empty((*tokens.shape, weight.shape[1]), dtype=scale.dtype)
