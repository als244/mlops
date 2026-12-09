"""FP32 gradient rows with an in-band int32 key and a bounded open-addressed index."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installations use the ordinary torch path.
    triton = None


def is_row_sparse(gradient, shape):
    return (
        len(shape) == 2
        and gradient.ndim == 2
        and gradient.dtype == torch.float32
        and gradient.shape[1] == shape[1] + 1
        and gradient.shape[0] >= 3
        and gradient.shape[0] % 2 == 1
    )


if triton is not None:

    @triton.jit
    def _home(row, slots):
        return (row.to(tl.uint32) * 2654435761 % slots).to(tl.int64)

    @triton.jit
    def claim_row(gradient, row, width, slots):
        keys = gradient.to(tl.pointer_type(tl.int32))
        slot = _home(row, slots)
        key = row.to(tl.int32) + 1
        previous = tl.atomic_cas(keys + slot * (width + 1), 0, key)
        attempts = 1
        while (previous != 0) & (previous != key) & (attempts < slots):
            slot = (slot + 1) % slots
            previous = tl.atomic_cas(keys + slot * (width + 1), 0, key)
            attempts += 1
        ok = (previous == 0) | (previous == key)
        if previous == 0:
            count = tl.atomic_add(keys + (width.to(tl.int64) + 1) * slots + 1, 1)
            ok = ok & (count < slots // 2)
        if not ok:
            tl.atomic_xchg(keys + (width.to(tl.int64) + 1) * slots, 1)
        return tl.where(ok, slot, -1)

    @triton.jit
    def read_gradient(
        gradient, offsets, mask, WIDTH: tl.constexpr, SLOTS: tl.constexpr
    ):
        if WIDTH == 0:
            result = tl.load(gradient + offsets, mask=mask, other=0).to(tl.float32)
        else:
            rows = offsets // WIDTH
            keys = gradient.to(tl.pointer_type(tl.int32))
            slot = _home(rows, SLOTS)
            key = tl.load(keys + slot * (WIDTH + 1), mask=mask, other=0)
            pending = mask & (key != 0) & (key != rows + 1)
            probes = 1
            while (tl.max(pending.to(tl.int32), 0) != 0) & (probes < SLOTS):
                slot = tl.where(pending, (slot + 1) % SLOTS, slot)
                key = tl.load(keys + slot * (WIDTH + 1), mask=mask, other=0)
                pending = mask & (key != 0) & (key != rows + 1)
                probes += 1
            result = tl.load(
                gradient + slot * (WIDTH + 1) + 1 + offsets % WIDTH,
                mask=mask & (key == rows + 1),
                other=0,
            ).to(tl.float32)
        return result
