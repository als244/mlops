"""LayerNorm with a fixed per-row reduction and FP32 affine arithmetic."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # noqa: BLE001 - allow CPU use when optional Triton cannot load
    triton = None
    tl = None


_BLOCK = 1024
_MAX_ROW = 8192
_ROWS_PER_PROGRAM = 64


if triton is not None:

    @triton.jit
    def _store_affine(output, weight, bias, columns, mask, normalized):
        scale = tl.load(weight + columns, mask, 0.0).to(tl.float32)
        result = normalized * scale
        if bias is not None:
            result += tl.load(bias + columns, mask, 0.0).to(tl.float32)
        tl.store(output + columns, result, mask)

    @triton.jit
    def _forward_kernel(
        x,
        weight,
        bias,
        output,
        means,
        rstds,
        eps,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        x += row * WIDTH
        output += row * WIDTH
        columns = tl.arange(0, BLOCK)
        if WIDTH <= BLOCK:
            # Keep ordinary rows in registers through both reductions and the affine.
            mask = columns < WIDTH
            value = tl.load(x + columns, mask, 0.0).to(tl.float32)
            mean = tl.sum(value, 0) / WIDTH
            centered = tl.where(mask, value - mean, 0.0)
            rstd = tl.rsqrt(tl.sum(centered * centered, 0) / WIDTH + eps)
            _store_affine(output, weight, bias, columns, mask, centered * rstd)
        else:
            # Bound register use even for widths larger than a Triton block.
            total = tl.zeros((BLOCK,), tl.float32)
            for offset in range(0, WIDTH, BLOCK):
                idx = offset + columns
                total += tl.load(x + idx, idx < WIDTH, 0.0).to(tl.float32)
            mean = tl.sum(total, 0) / WIDTH
            squares = tl.zeros((BLOCK,), tl.float32)
            for offset in range(0, WIDTH, BLOCK):
                idx = offset + columns
                value = tl.load(x + idx, idx < WIDTH, 0.0).to(tl.float32)
                centered = tl.where(idx < WIDTH, value - mean, 0.0)
                squares += centered * centered
            rstd = tl.rsqrt(tl.sum(squares, 0) / WIDTH + eps)
            for offset in range(0, WIDTH, BLOCK):
                idx = offset + columns
                value = tl.load(x + idx, idx < WIDTH, 0.0).to(tl.float32)
                _store_affine(
                    output, weight, bias, idx, idx < WIDTH, (value - mean) * rstd
                )
        tl.store(means + row, mean)
        tl.store(rstds + row, rstd)

    @triton.jit
    def _backward_kernel(
        grad_ptr,
        x_ptr,
        mean_ptr,
        rstd_ptr,
        weight_ptr,
        grad_x_ptr,
        partial_weight_ptr,
        partial_bias_ptr,
        rows,
        width,
        ROWS_PER_PROGRAM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        program = tl.program_id(0).to(tl.int64)
        columns = tl.arange(0, BLOCK)
        for row_offset in range(ROWS_PER_PROGRAM):
            row = program * ROWS_PER_PROGRAM + row_offset
            live = row < rows
            mean = tl.load(mean_ptr + row, mask=live, other=0.0)
            rstd = tl.load(rstd_ptr + row, mask=live, other=0.0)
            sum_grad = tl.zeros((BLOCK,), tl.float32)
            sum_product = tl.zeros((BLOCK,), tl.float32)
            for offset in range(0, width, BLOCK):
                mask = live & (offset + columns < width)
                value = tl.load(
                    x_ptr + row * width + offset + columns,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                grad = tl.load(
                    grad_ptr + row * width + offset + columns,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                weight = tl.load(
                    weight_ptr + offset + columns,
                    mask=offset + columns < width,
                    other=0.0,
                ).to(tl.float32)
                normalized = (value - mean) * rstd
                grad_normalized = grad * weight
                sum_grad += tl.where(mask, grad_normalized, 0.0)
                sum_product += tl.where(mask, grad_normalized * normalized, 0.0)
            correction_1 = tl.sum(sum_grad) / width
            correction_2 = tl.sum(sum_product) / width

            for offset in range(0, width, BLOCK):
                mask = live & (offset + columns < width)
                value = tl.load(
                    x_ptr + row * width + offset + columns,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                grad = tl.load(
                    grad_ptr + row * width + offset + columns,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                weight = tl.load(
                    weight_ptr + offset + columns,
                    mask=offset + columns < width,
                    other=0.0,
                ).to(tl.float32)
                normalized = (value - mean) * rstd
                grad_normalized = grad * weight
                grad_x = rstd * (
                    grad_normalized - correction_1 - normalized * correction_2
                )
                tl.store(
                    grad_x_ptr + row * width + offset + columns,
                    grad_x.to(grad_x_ptr.dtype.element_ty),
                    mask=mask,
                )
                weight_partial = partial_weight_ptr + program * width + offset + columns
                bias_partial = partial_bias_ptr + program * width + offset + columns
                previous_weight = tl.load(
                    weight_partial,
                    mask=offset + columns < width,
                    other=0.0,
                )
                previous_bias = tl.load(
                    bias_partial,
                    mask=offset + columns < width,
                    other=0.0,
                )
                tl.store(
                    weight_partial,
                    previous_weight + tl.where(mask, grad * normalized, 0.0),
                    mask=offset + columns < width,
                )
                tl.store(
                    bias_partial,
                    previous_bias + tl.where(mask, grad, 0.0),
                    mask=offset + columns < width,
                )


def layer_norm_forward(x, weight, bias, eps):
    width = x.shape[-1]
    rows = x.numel() // width
    output = torch.empty_like(x)
    mean = torch.empty(rows, dtype=torch.float32, device=x.device)
    rstd = torch.empty_like(mean)
    if (
        triton is not None
        and x.is_cuda
        and x.is_contiguous()
        and weight.is_contiguous()
        and (bias is None or bias.is_contiguous())
    ):
        _forward_kernel[(rows,)](
            x,
            weight,
            bias,
            output,
            mean,
            rstd,
            float(eps),
            WIDTH=width,
            BLOCK=triton.next_power_of_2(width) if width <= _MAX_ROW else _BLOCK,
            num_warps=4,
        )
        return output, mean, rstd
    x_float = x.reshape(rows, width).float()
    mean_value = x_float.mean(-1)
    rstd_value = torch.rsqrt(
        (x_float - mean_value.unsqueeze(-1)).square().mean(-1) + float(eps)
    )
    normalized = (x_float - mean_value.unsqueeze(-1)) * rstd_value.unsqueeze(-1)
    result = normalized * weight.float()
    if bias is not None:
        result = result + bias.float()
    output.copy_(result.to(x.dtype).reshape_as(x))
    mean.copy_(mean_value)
    rstd.copy_(rstd_value)
    return output, mean, rstd


def layer_norm_backward(grad_output, x, weight, mean, rstd, grad_weight_dtype=None):
    """Return ``(grad_x, grad_weight, grad_bias)``, the weight's and bias's at
    ``grad_weight_dtype`` -- the weight's own when ``None``."""
    width = x.shape[-1]
    rows = x.numel() // width
    grad_output = grad_output.contiguous()
    grad_x = torch.empty_like(x)
    if (
        triton is not None
        and x.is_cuda
        and x.is_contiguous()
        and weight.is_contiguous()
    ):
        programs = triton.cdiv(rows, _ROWS_PER_PROGRAM)
        partials = torch.zeros(
            (2, programs, width), dtype=torch.float32, device=x.device
        )
        _backward_kernel[(programs,)](
            grad_output,
            x,
            mean,
            rstd,
            weight,
            grad_x,
            partials[0],
            partials[1],
            rows,
            width,
            ROWS_PER_PROGRAM=_ROWS_PER_PROGRAM,
            BLOCK=_BLOCK,
        )
        output_dtype = weight.dtype if grad_weight_dtype is None else grad_weight_dtype
        return (
            grad_x,
            partials[0].sum(0).to(output_dtype),
            partials[1].sum(0).to(output_dtype),
        )
    x_float = x.reshape(rows, width).float()
    normalized = (x_float - mean.unsqueeze(-1)) * rstd.unsqueeze(-1)
    grad_rows = grad_output.reshape(rows, width).float()
    grad_normalized = grad_rows * weight.float()
    grad_x.copy_(
        (
            rstd.unsqueeze(-1)
            * (
                grad_normalized
                - grad_normalized.mean(-1, keepdim=True)
                - normalized * (grad_normalized * normalized).mean(-1, keepdim=True)
            )
        )
        .to(x.dtype)
        .reshape_as(x)
    )
    output_dtype = weight.dtype if grad_weight_dtype is None else grad_weight_dtype
    grad_weight = (grad_rows * normalized).sum(0).to(output_dtype)
    grad_bias = grad_rows.sum(0).to(output_dtype)
    return grad_x, grad_weight, grad_bias


__all__ = [
    "layer_norm_backward",
    "layer_norm_forward",
]
