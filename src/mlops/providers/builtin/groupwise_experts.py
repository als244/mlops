"""Grouped expert projections over frozen 1x16 NVFP4 or 1x32 MXFP8 checkpoint rows."""

import itertools
from importlib.util import find_spec

import torch

from ...dispatch.costs import flop_formula
from ...dispatch.logical_costs import expert_projection_flops

_TRITON_AVAILABLE = find_spec("triton") is not None


def checkpoint_cuda_available(device, payload_dtype, *, allow_software_fp4=True):
    """Whether CUDA supports this recipe, optionally excluding emulated FP4 GEMMs."""
    if device.type != "cuda" or not _TRITON_AVAILABLE:
        return False
    capability = torch.cuda.get_device_capability(device)
    if payload_dtype == torch.uint8:
        return capability >= ((9, 0) if allow_software_fp4 else (10, 0))
    return payload_dtype == torch.float8_e4m3fn and capability >= (8, 9)


def decode_groups(payload, scales, factor=None, *, dtype=torch.bfloat16):
    """Decode complete consecutive input-column groups. Factor broadcasts over groups."""
    if factor is None:
        values = payload.float().reshape(*scales.shape, 32)
        from ...microscaling import power_of_two

        scale = power_of_two(scales)
        return (values * scale.unsqueeze(-1)).to(dtype)
    codes = torch.stack((payload & 15, payload >> 4), dim=-1).long()
    levels = payload.new_tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
    )
    values = levels[codes].reshape(*scales.shape, 16) * scales.float().unsqueeze(-1)
    return (values * factor.unsqueeze(-1)).to(dtype)


def _cpu_product(x, payload, scales, offsets, factor, transpose):
    _, rows, packed = payload.shape
    cols = packed * (2 if factor is not None else 1)
    n = cols if transpose else rows
    # Decode one expert at a time in the CPU reference, including empty segments.
    parts = []
    ends = offsets.tolist()
    for e, (start, stop) in enumerate(itertools.pairwise(ends)):
        if start == stop:
            continue
        scale = None if factor is None else factor[e]
        weight = decode_groups(payload[e], scales[e], scale, dtype=x.dtype).reshape(
            rows, cols
        )
        parts.append(x[start:stop] @ (weight if transpose else weight.T))
    return torch.cat(parts) if parts else x.new_empty((0, n))


@torch.library.custom_op("mlops::groupwise_expert_linear", mutates_args=())
def _product(
    x: torch.Tensor,
    payload: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    factor: torch.Tensor | None,
    transpose: bool,
) -> torch.Tensor:
    if x.device.type == "cpu":
        return _cpu_product(x, payload, scales, offsets, factor, transpose)
    from ...kernels.groupwise_experts import decoded_grouped_product

    return decoded_grouped_product(x, payload, scales, offsets, factor, transpose)


@_product.register_fake
def _fake(x, payload, scales, offsets, factor, transpose):
    width = (
        payload.shape[2] * (2 if factor is not None else 1)
        if transpose
        else payload.shape[1]
    )
    return x.new_empty((x.shape[0], width))


def _setup(ctx, inputs, output):
    _, payload, scales, offsets, factor, transpose = inputs
    ctx.save_for_backward(payload, scales, offsets, factor)
    ctx.transpose = transpose


def _backward(ctx, grad):
    return (
        _product(grad, *ctx.saved_tensors, not ctx.transpose),
        None,
        None,
        None,
        None,
        None,
    )


_product.register_autograd(_backward, setup_context=_setup)


@flop_formula(_product)
def _flops(x, payload, scales, offsets, factor, transpose, out_val=None):
    columns = payload.shape[2] * (2 if factor is not None else 1)
    return expert_projection_flops(x.shape[0], columns, payload.shape[1])


@torch.library.custom_op("mlops::microscaled_expert_linear", mutates_args=())
def _native(
    x: torch.Tensor,
    payload: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    amax: torch.Tensor | None,
    denominator: torch.Tensor | None,
) -> torch.Tensor:
    if x.is_cuda:
        from ...kernels.microscaling.product import native_product

        return native_product(x, payload, scales, offsets, amax, denominator)
    from ...microscaling import mxfp8, nvfp4

    if amax is not None:
        codes, block, row_max = nvfp4(x)
        rows = decode_groups(
            codes, block, x.new_ones((), dtype=torch.float32), dtype=torch.float32
        ).reshape_as(x)
    else:
        codes, block = mxfp8(x)
        rows = decode_groups(codes, block, dtype=torch.float32).reshape_as(x)
    result = x.new_empty((x.shape[0], payload.shape[1]))
    for expert, (start, stop) in enumerate(itertools.pairwise(offsets.tolist())):
        if start == stop:
            continue
        factor = None if amax is None else amax.new_ones(())
        weight = decode_groups(
            payload[expert], scales[expert], factor, dtype=torch.float32
        ).reshape(payload.shape[1], x.shape[1])
        product = rows[start:stop] @ weight.T
        if amax is not None:
            product *= (
                (row_max[start:stop] * amax[expert])
                * (1536.0 * denominator).reciprocal()
            )[:, None]
        result[start:stop] = product
    return result


@_native.register_fake
def _native_fake(x, payload, scales, offsets, amax, denominator):
    return x.new_empty((x.shape[0], payload.shape[1]))


def _native_setup(ctx, inputs, output):
    _, payload, scales, offsets, amax, denominator = inputs
    ctx.save_for_backward(payload, scales, offsets, amax, denominator)


def _input_gradient(grad, payload, scales, offsets, amax, denominator):
    factor = amax / denominator if amax is not None else None
    # Draw in the captured graph so the worker owns and checkpoints the generator.
    seed = torch.randint(2**31 - 1, (), device=grad.device)
    return _mx_dgrad(grad, payload, scales, offsets, factor, seed)


def _native_backward(ctx, grad):
    return _input_gradient(grad, *ctx.saved_tensors), None, None, None, None, None


_native.register_autograd(_native_backward, setup_context=_native_setup)


@flop_formula(_native)
def _native_flops(x, payload, scales, offsets, amax, denominator, out_val=None):
    return expert_projection_flops(x.shape[0], x.shape[1], payload.shape[1])


def _cpu_mxfp8_rows(values, generator=None):
    from torch.nn.functional import pad

    from ...microscaling import mxfp8

    width = values.shape[-1]
    random = (
        torch.rand(values.shape, generator=generator) if generator is not None else None
    )
    # The transposed reduction can end inside a 32-value block. CUDA masks
    # its tail with zero. Draw random values only for actual weight elements.
    if padding := -width % 32:
        values = pad(values, (0, padding))
        if random is not None:
            random = pad(random, (0, padding))
    codes, scales = mxfp8(values, random)
    return decode_groups(codes, scales, dtype=torch.float32).reshape_as(values)[
        ..., :width
    ]


@torch.library.custom_op("mlops::microscaled_expert_dgrad", mutates_args=())
def _mx_dgrad(
    grad: torch.Tensor,
    payload: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    factor: torch.Tensor | None,
    seed: torch.Tensor,
) -> torch.Tensor:
    if grad.is_cuda:
        from ...kernels.groupwise_experts import grouped_product, prequantized_dgrad

        # Reuse each stochastic transposed block across the expert's row tiles.
        # Small batches round inside the product to avoid preparing a full bank.
        if grad.shape[0] >= 64 * payload.shape[0]:
            block_scaled = (
                grad.dtype == torch.bfloat16
                and grad.shape[1] % 32 == 0
                and torch.cuda.get_device_capability(grad.device) == (12, 0)
            )
            return prequantized_dgrad(
                grad, payload, scales, offsets, factor, seed, block_scaled=block_scaled
            )
        return grouped_product(grad, payload, scales, offsets, factor, True, seed=seed)
    generator = torch.Generator().manual_seed(int(seed))
    g = _cpu_mxfp8_rows(grad)
    k = payload.shape[2] * (2 if factor is not None else 1)
    result = grad.new_empty((grad.shape[0], k))
    for e, (lo, hi) in enumerate(itertools.pairwise(offsets.tolist())):
        if lo == hi:
            continue
        weight = (
            decode_groups(
                payload[e],
                scales[e],
                None if factor is None else factor[e],
                dtype=torch.float32,
            )
            .reshape(grad.shape[1], k)
            .T
        )
        result[lo:hi] = g[lo:hi] @ _cpu_mxfp8_rows(weight, generator).T
    return result


@_mx_dgrad.register_fake
def _mx_dgrad_fake(grad, payload, scales, offsets, factor, seed):
    return grad.new_empty(
        (grad.shape[0], payload.shape[2] * (2 if factor is not None else 1))
    )


@flop_formula(_mx_dgrad)
def _mx_dgrad_flops(grad, payload, scales, offsets, factor, seed, out_val=None):
    return _flops(grad, payload, scales, offsets, factor, True)
