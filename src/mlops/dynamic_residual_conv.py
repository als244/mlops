"""Packed residual convolution with a per-token, per-head dynamic tap projection."""

from .providers.builtin.dynamic_residual_conv import (
    DynamicResidualConv,
    dynamic_residual_conv,
)

__all__ = ["DynamicResidualConv", "dynamic_residual_conv"]
