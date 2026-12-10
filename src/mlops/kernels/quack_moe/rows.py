"""FP8 row payloads and saved-state helpers, independent of transport."""

from dataclasses import dataclass

import torch

from .quantize_rows import quantize_rows_fp8
from .scale_rows import scale_rows
from .swiglu_rows import routed_swiglu_rows_backward


@dataclass
class FP8Rows:
    data: torch.Tensor
    scales: torch.Tensor


def row_data(value):
    return value.data if isinstance(value, FP8Rows) else value


def quantized_rows(value):
    if isinstance(value, FP8Rows):
        return value.data, value.scales
    return quantize_rows_fp8(value)


def gradient_rows(value):
    if isinstance(value, FP8Rows):
        return value.data, value.scales
    return value, None


def mask_rows_tail(pointwise, value, end):
    pointwise.mask_tail(row_data(value), end)
    if isinstance(value, FP8Rows):
        pointwise.mask_tail(value.scales, end)


def save_rows(value):
    """Return only ordinary tensors for the custom operator's saved-state ABI."""
    data, scales = gradient_rows(value)
    return data, [] if scales is None else [scales]


def restore_rows(data, extra):
    return FP8Rows(data, extra[0]) if extra else data


def empty_bf16_rows(value):
    data = row_data(value)
    return torch.empty(data.shape, device=data.device, dtype=torch.bfloat16)


def bf16_rows(value):
    return (
        scale_rows(value.data, value.scales, dtype=torch.bfloat16)
        if isinstance(value, FP8Rows)
        else value
    )


def scaled_rows(value, probabilities, out):
    """Each routed row scaled by its route score in FP32 and rounded once into
    ``out``, which keeps the rows' dtype."""
    if out.dtype != value.dtype:
        raise ValueError("A routed output keeps its rows' dtype")
    return scale_rows(value, probabilities, out=out)


def down_derivative(preact, r, probabilities, swiglu_limit=None):
    """``(dpreact, a', dscore)`` of a routed down projection from the cotangent
    ``r`` of each unscaled row: the interleaved pre-activation gradient, the
    score-scaled activation, both BF16, and the score gradient in FP32."""
    if preact.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 pre-activation rows")
    dscore, dpreact, scaled = routed_swiglu_rows_backward(
        r, preact, probabilities, scaled_activation=True, limit=swiglu_limit
    )
    return dpreact, scaled, dscore
