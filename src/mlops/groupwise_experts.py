"""Grouped expert projections over frozen 1x16 NVFP4 or 1x32 MXFP8 checkpoint rows."""

import torch

from .providers.builtin.groupwise_experts import (
    _product,
    checkpoint_cuda_available,
    decode_groups,
)


def _validate(x, payload, scales, offsets, factor):
    """Project sorted rows. Offsets delimit one segment per expert, including empty ones."""
    experts, rows, columns = payload.shape
    nvfp4 = factor is not None
    width = columns * (2 if nvfp4 else 1)
    group = 16 if nvfp4 else 32
    if (
        x.dtype not in (torch.bfloat16, torch.float16)
        or x.ndim != 2
        or x.shape[1] != width
        or width % group
        or scales.shape != (experts, rows, width // group)
        or offsets.shape != (experts + 1,)
        or offsets.dtype != torch.int32
        or payload.dtype != (torch.uint8 if nvfp4 else torch.float8_e4m3fn)
        or scales.dtype != (torch.float8_e4m3fn if nvfp4 else torch.uint8)
        or (nvfp4 and (factor.shape != (experts,) or factor.dtype != torch.float32))
        or any(t.device != x.device for t in (payload, scales, offsets))
        or (nvfp4 and factor.device != x.device)
    ):
        raise ValueError(
            "incompatible grouped expert payload, scales, offsets or activation geometry"
        )
    if (
        payload.requires_grad
        or scales.requires_grad
        or (nvfp4 and factor.requires_grad)
    ):
        raise ValueError("packed expert weights and scales must be frozen")


def grouped_linear(x, payload, scales, offsets, factor=None):
    """BF16/FP16 projection on decoded weights without activation quantization."""
    _validate(x, payload, scales, offsets, factor)
    return _product(x, payload, scales, offsets.contiguous(), factor, False)


def _select_native(
    x,
    payload,
    scales,
    offsets,
    amax,
    denominator,
    order,
    slots,
    keep_rows,
    adapter=None,
):
    from .dispatch import resolve_implementation

    if (amax is None) != (denominator is None) or x.dtype != torch.bfloat16:
        raise ValueError(
            "native expert activations must be BF16 and both outer scale tensors must be supplied for NVFP4"
        )
    if denominator is not None and (
        denominator.shape != (1,)
        or denominator.dtype != torch.float32
        or denominator.device != x.device
        or denominator.requires_grad
    ):
        raise ValueError("expected one frozen FP32 outer scale denominator")
    _validate(x, payload, scales, offsets, amax)
    args = (
        x,
        payload,
        scales,
        offsets.contiguous(),
        amax,
        denominator,
        order,
        slots,
        keep_rows,
        adapter,
    )
    implementation = resolve_implementation(
        "microscaled_expert_linear", *args, surface="semantic"
    )
    return implementation.apply(*args)


def native_grouped_linear(x, payload, scales, offsets, amax=None, denominator=None):
    """Checkpoint W4A4/W8A8 projection over expert-sorted BF16 rows."""
    return _select_native(
        x, payload, scales, offsets, amax, denominator, None, None, False
    )[1]


def routed_native_grouped_linear(
    x,
    order,
    slots,
    payload,
    scales,
    offsets,
    amax=None,
    denominator=None,
    *,
    keep_rows=False,
    adapter=None,
):
    """Return the optional adapter A projection and frozen product in expert order.

    An explicit keep_rows request returns full-width BF16 rows instead of the
    adapter projection. A base-only call leaves the first result empty (None).
    """
    if adapter is not None and (
        keep_rows
        or adapter.ndim != 3
        or adapter.shape[0] != payload.shape[0]
        or adapter.shape[-1] != x.shape[-1]
        or adapter.dtype != x.dtype
        or adapter.device != x.device
    ):
        raise ValueError(
            "expected a colocated [experts, rank, input] adapter, exclusive with keep_rows"
        )
    if (
        slots.ndim != 2
        or slots.shape[0] != x.shape[0]
        or slots.shape[1] < 1
        or order.ndim != 1
        or order.numel() != slots.numel()
        or order.dtype not in (torch.int32, torch.int64)
        or slots.dtype not in (torch.int32, torch.int64)
        or order.device != x.device
        or slots.device != x.device
    ):
        raise ValueError(
            "expected colocated assignment order [tokens * top_k] and inverse slots [tokens, top_k]"
        )
    return _select_native(
        x,
        payload,
        scales,
        offsets,
        amax,
        denominator,
        order,
        slots.contiguous(),
        keep_rows,
        adapter,
    )


__all__ = [
    "checkpoint_cuda_available",
    "decode_groups",
    "grouped_linear",
    "native_grouped_linear",
    "routed_native_grouped_linear",
]
