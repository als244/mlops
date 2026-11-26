"""Packed residual convolutions and FP32 gates shared by eager and compiled Inkling."""

from .providers.builtin.inkling_activation import (
    PackedResidualConv,
    packed_residual_conv,
    residual_tap_mix,
    routed_softcapped_swiglu,
    sigmoid_gated_value,
)

__all__ = [
    "PackedResidualConv",
    "packed_residual_conv",
    "residual_tap_mix",
    "routed_softcapped_swiglu",
    "sigmoid_gated_value",
]
