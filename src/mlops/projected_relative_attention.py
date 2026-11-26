"""Bound the query-relative bias and its gradient by processing independent GQA groups."""

from .providers.builtin.projected_relative_attention import (
    projected_relative_gqa,
)

__all__ = ["projected_relative_gqa"]
