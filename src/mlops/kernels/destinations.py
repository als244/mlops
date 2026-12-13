"""Validation shared by operators that write into a caller's dense result."""

import torch


def check_output(out, reference, *reads, shape=None):
    if (
        out.device != reference.device
        or out.dtype != reference.dtype
        or out.shape != (reference.shape if shape is None else shape)
        or not out.is_contiguous()
        or out.is_conj()
        or out.is_neg()
        or any(torch._C._overlaps(out, x) for x in (reference, *reads))
    ):
        raise ValueError(
            "expected a disjoint contiguous output with matching shape, device and dtype"
        )
