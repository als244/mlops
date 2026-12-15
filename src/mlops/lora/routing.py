"""Compatibility imports for the original adapter routing API."""

from ..providers.routed_rows import (
    combine_rows,
    dispatch_rows,
    layout,
    routing,
    routing_logits,
    statistics,
    sum_rows,
)

__all__ = [
    "combine_rows",
    "dispatch_rows",
    "layout",
    "routing",
    "routing_logits",
    "statistics",
    "sum_rows",
]
