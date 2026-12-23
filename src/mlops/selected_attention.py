"""Selected causal block attention and compressed index scoring."""

from .providers.builtin.selected_attention import (
    select_compressed_blocks as _select_compressed_blocks,
)
from .providers.builtin.selected_attention import (
    selected_block_attention,
)


def select_compressed_blocks(
    q, pooled, ends, positions, block_size, budget, *, physical_blocks=False, context=""
):
    """Select causal blocks and return the packed start indices.

    Set ``physical_blocks=True`` only for physical-order pools. Each column j
    must have end -1 or an end in [j * block_size, (j + 1) * block_size).
    This allows skipping future columns without inspecting device data.
    """
    # Keep the score tile's allocation choice in the graph. Older CP
    # captures omit this argument and retain their original workspace.
    wide_scores = bool(context) and physical_blocks and pooled.shape[1] > 65536
    return _select_compressed_blocks(
        q,
        pooled,
        ends,
        positions,
        block_size,
        budget,
        physical_blocks,
        context,
        wide_scores,
    )


__all__ = ["select_compressed_blocks", "selected_block_attention"]
