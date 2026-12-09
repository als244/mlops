"""Selected causal block attention and compressed index scoring."""

from .providers.builtin.selected_attention import (
    select_compressed_blocks as _select_compressed_blocks,
)
from .providers.builtin.selected_attention import (
    selected_block_attention,
)


def select_compressed_blocks(q, pooled, ends, positions, block_size, budget):
    """Select causal blocks for each query and return their packed start indices."""
    return _select_compressed_blocks(q, pooled, ends, positions, block_size, budget)


__all__ = ["select_compressed_blocks", "selected_block_attention"]
