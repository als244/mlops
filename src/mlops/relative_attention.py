"""Packed relative grouped attention with a learned softmax sink."""

from .providers.builtin.relative_attention import (
    relative_gqa_fused,
    relative_gqa_query_blocks,
)

__all__ = ["relative_gqa_fused", "relative_gqa_query_blocks"]
