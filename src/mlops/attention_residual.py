"""Per-token attention over RMS-normalized residual blocks."""

from .providers.builtin.attention_residual import (
    attention_residual,
    attention_residual_streams,
)

__all__ = ["attention_residual", "attention_residual_streams"]
