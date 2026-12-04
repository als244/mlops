"""Shared allocation policy for chunked language-model head operations."""

HEAD_CHUNK_SCRATCH_BYTES = 512 << 20


def default_head_chunk_size(vocab_size: int) -> int:
    """Size a 256-row-aligned chunk using the BF16 logits scratch target."""
    rows = HEAD_CHUNK_SCRATCH_BYTES // (2 * int(vocab_size))
    return max(512, (rows // 256) * 256)


def loss_normalizer(rows, valid_rows, reduction):
    """Return the denominator for the scalar head-loss API."""
    if reduction not in ("mean", "sum"):
        raise ValueError(f"reduction must be 'mean' or 'sum'; got {reduction!r}")
    if reduction == "sum":
        if valid_rows is not None:
            raise ValueError("valid_rows names the mean's denominator; a sum has none")
        return 1
    normalizer = rows if valid_rows is None else int(valid_rows)
    if not 0 < normalizer <= rows:
        raise ValueError(f"valid_rows must be in [1, {rows}]; got {normalizer}")
    return normalizer


__all__ = ["HEAD_CHUNK_SCRATCH_BYTES", "default_head_chunk_size", "loss_normalizer"]
