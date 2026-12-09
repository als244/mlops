"""Grouped projections directly from checkpoint-format block-scaled weights."""

from itertools import pairwise

import torch

from ..block_fp8 import BlockFP8Weight
from ..dispatch.context import weight_gradient_dtype
from ..dispatch.costs import flop_formula
from ..kernels.block_fp8 import dequantize_blocks, grouped_block_gemm
from .grouped import _backward as grouped_backward


@torch.library.custom_op("mlops::block_fp8_grouped_projection", mutates_args=())
def _product(
    rows: torch.Tensor,
    data: torch.Tensor,
    scales: torch.Tensor | None,
    offsets: torch.Tensor,
    transposed: bool,
    precision: str,
    grad_dtype: torch.dtype | None,
    need_rows: bool,
    need_weight: bool,
) -> torch.Tensor:
    if scales is None:
        raise ValueError("physical block-FP8 projection requires block scales")
    if rows.is_cuda:
        capability = torch.cuda.get_device_capability(rows.device)
        native = capability >= (8, 9)
        if precision == "fp8_block" and not native:
            raise ValueError(
                "explicit fp8_block math requires compute capability 8.9 or newer"
            )
        return grouped_block_gemm(
            rows.contiguous(),
            data,
            scales,
            offsets,
            transposed=transposed,
            math="fp8_dynamic" if native and precision != "bf16" else "bf16",
            out_dtype=rows.dtype,
            # The 128-row, four-stage Hopper tile exceeds the 99 KiB
            # per-block shared-memory limit on consumer Ampere and Blackwell.
            block_rows=64 if capability[0] in (8, 12) else None,
            num_stages=2 if capability[0] in (8, 12) else None,
        )
    if precision == "fp8_block":
        raise ValueError("explicit fp8_block math requires a supported CUDA device")
    # Bound the CPU fallback to the largest individual expert.
    result = rows.new_empty(rows.shape[0], data.shape[2 if transposed else 1])
    bounds = offsets.tolist()
    for expert, (start, stop) in enumerate(pairwise(bounds)):
        if start != stop:
            weight = dequantize_blocks(
                data[expert : expert + 1], scales[expert : expert + 1], dtype=rows.dtype
            )[0]
            result[start:stop] = rows[start:stop] @ (weight if transposed else weight.T)
    return result


@_product.register_fake
def _fake(
    rows,
    data,
    scales,
    offsets,
    transposed,
    precision,
    grad_dtype,
    need_rows,
    need_weight,
):
    return rows.new_empty((rows.shape[0], data.shape[2 if transposed else 1]))


@flop_formula(_product)
def _flops(rows, data, *_args, out_val=None):
    return 2 * rows.shape[0] * data.shape[1] * data.shape[2]


def _unwrap(cls, func, types, args, kwargs):
    rows, weight, scales, *rest = args
    if scales is not None or kwargs:
        raise ValueError("a block-FP8 container supplies its own scales")
    return func(rows, weight._data, weight._scale, *rest)


_product.register_torch_dispatch(BlockFP8Weight, _unwrap)


def _setup(ctx, inputs, output):
    (
        rows,
        weight,
        scales,
        offsets,
        transposed,
        precision,
        grad_dtype,
        need_rows,
        need_weight,
    ) = inputs
    ctx.save_for_backward(
        rows if need_weight else None,
        weight if need_rows else None,
        scales if need_rows else None,
        offsets,
    )
    ctx.shape, ctx.precision, ctx.grad_dtype = (
        tuple(weight.shape),
        precision,
        grad_dtype,
    )
    ctx.transposed = transposed


def _gradients(ctx, grad):
    x, weight, scales, offsets = ctx.saved_tensors
    dx = (
        None
        if weight is None
        else _product(
            grad,
            weight,
            scales,
            offsets,
            not ctx.transposed,
            ctx.precision,
            None,
            False,
            False,
        )
    )
    dw = (
        None
        if x is None
        else grouped_backward(grad, x, None, offsets, list(ctx.shape), ctx.grad_dtype)[
            1
        ]
    )
    return dx, dw, None, None, None, None, None, None, None


_product.register_autograd(_gradients, setup_context=_setup)


def block_projection(x, weight, offsets, precision):
    grad = torch.is_grad_enabled()
    return _product(
        x,
        weight,
        None,
        offsets,
        False,
        precision or "auto",
        weight_gradient_dtype(),
        grad and x.requires_grad,
        grad and weight.requires_grad,
    )
