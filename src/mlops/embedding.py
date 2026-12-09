"""Model-facing embedding semantic façade."""

from __future__ import annotations

import torch

from .dispatch import resolve_implementation
from .providers.builtin.embedding import scaled_fp8_embedding as _scaled_embedding


def embedding(tokens: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Look up ``tokens[*]`` in ``weight[V, D]`` and return ``[* , D]``."""
    implementation = resolve_implementation(
        "embedding", tokens, weight, surface="semantic"
    )
    return implementation.apply(tokens, weight)


def scaled_fp8_embedding(
    tokens: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Gather selected rows from a frozen E4M3 table and apply its shared scale."""
    return _scaled_embedding(tokens, weight, scale)


__all__ = ["embedding", "scaled_fp8_embedding"]
