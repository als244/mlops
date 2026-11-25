"""Architecture selection for Inkling's checkpoint-scaled expert projections."""

import torch

from ...dispatch.context import weight_gradient_dtype
from ...dispatch.costs import flop_formula
from ...dispatch.logical_costs import expert_projection_flops
from ...dispatch.registry import Implementation, SupportResult, register_implementation
from ...groupwise_experts import (
    _input_gradient,
    _native,
    _native_backward,
    _native_fake,
    _native_flops,
    _native_setup,
    checkpoint_cuda_available,
)
from ...lora.grouped import grouped_linear
from ...lora.routing import dispatch_rows


@torch.library.custom_op("mlops::routed_microscaled_expert_linear", mutates_args=())
def _routed(
    x: torch.Tensor,
    payload: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    amax: torch.Tensor | None,
    denominator: torch.Tensor | None,
    order: torch.Tensor,
    slots: torch.Tensor,
    keep_rows: bool,
    block_scaled_mx: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _project_tokens(
        x,
        payload,
        scales,
        offsets,
        amax,
        denominator,
        order,
        slots,
        keep_rows,
        block_scaled_mx,
    )


def _project_tokens(
    x,
    payload,
    scales,
    offsets,
    amax,
    denominator,
    order,
    slots,
    keep_rows,
    block_scaled_mx,
):
    from ...kernels.microscaling.product import native_product

    rows = x.new_empty((order.numel() if keep_rows else 0, x.shape[1]))
    y = native_product(
        x,
        payload,
        scales,
        offsets,
        amax,
        denominator,
        order=order,
        routed=rows if keep_rows else None,
        top_k=slots.shape[1],
        block_scaled_mx=block_scaled_mx,
    )
    return rows, y


@_routed.register_fake
def _routed_fake(
    x,
    payload,
    scales,
    offsets,
    amax,
    denominator,
    order,
    slots,
    keep_rows,
    block_scaled_mx,
):
    return (
        x.new_empty((order.numel() if keep_rows else 0, x.shape[1])),
        x.new_empty((order.numel(), payload.shape[1])),
    )


def _context(ctx, inputs, output):
    _, payload, scales, offsets, amax, den, _, slots, ctx.keep_rows, _ = inputs
    ctx.save_for_backward(slots, payload, scales, offsets, amax, den)
    ctx.set_materialize_grads(False)


def _backward(ctx, drows, dy):
    slots, *weight = ctx.saved_tensors
    grad = drows if ctx.keep_rows else None
    return (_token_gradient(grad, dy, slots, weight),) + (None,) * 9


def _token_gradient(grad, dy, slots, weight):
    if dy is not None:
        base = _input_gradient(dy, *weight)
        grad = base if grad is None else grad + base
    return (
        None
        if grad is None
        else torch.ops.mlops.lora_dispatch_bwd.default(grad.contiguous(), slots)
    )


_routed.register_autograd(_backward, setup_context=_context)


@flop_formula(_routed)
def _routed_flops(
    x,
    payload,
    scales,
    offsets,
    amax,
    denominator,
    order,
    slots,
    keep_rows,
    block_scaled_mx,
    out_val=None,
):
    return expert_projection_flops(order.numel(), x.shape[1], payload.shape[1])


@torch.library.custom_op("mlops::routed_microscaled_lora_up", mutates_args=())
def _lora_up(
    x: torch.Tensor,
    payload: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    amax: torch.Tensor | None,
    denominator: torch.Tensor | None,
    order: torch.Tensor,
    slots: torch.Tensor,
    a: torch.Tensor,
    grad_dtype: torch.dtype | None,
    block_scaled_mx: bool,
    need_x: bool,
    need_a: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    from ...kernels.moe_grouped_gemm import grouped_mm_forward

    # Both products read token rows directly in expert order. Only the
    # rank-wide adapter result and the frozen base product leave this boundary.
    _, y = _project_tokens(
        x,
        payload,
        scales,
        offsets,
        amax,
        denominator,
        order,
        slots,
        False,
        block_scaled_mx,
    )
    return grouped_mm_forward(x, a, offsets, order=order, top_k=slots.shape[1]), y


@_lora_up.register_fake
def _lora_up_fake(
    x,
    payload,
    scales,
    offsets,
    amax,
    denominator,
    order,
    slots,
    a,
    grad_dtype,
    block_scaled_mx,
    need_x,
    need_a,
):
    return x.new_empty((order.numel(), a.shape[1])), x.new_empty(
        (order.numel(), payload.shape[1])
    )


def _lora_context(ctx, inputs, output):
    x, w, s, ends, amax, den, order, slots, a, ctx.grad_dtype, _, need_x, need_a = (
        inputs
    )
    ctx.a_shape = tuple(a.shape)
    ctx.save_for_backward(
        x if need_a else None,
        order if need_a else None,
        slots,
        a if need_x else None,
        w,
        s,
        ends,
        amax,
        den,
    )
    ctx.set_materialize_grads(False)


def _lora_backward(ctx, dlow, dy):
    x, order, slots, a, w, s, offsets, amax, den = ctx.saved_tensors
    da = drows = None
    if dlow is not None:
        drows, da = torch.ops.mlops.lora_grouped_linear_bwd.default(
            dlow,
            x,
            a,
            offsets,
            list(ctx.a_shape),
            ctx.grad_dtype,
            order,
            slots.shape[1],
        )
    dx = (
        None
        if a is None
        else _token_gradient(drows, dy, slots, (w, s, offsets, amax, den))
    )
    return (dx,) + (None,) * 7 + (da, None, None, None, None)


_lora_up.register_autograd(_lora_backward, setup_context=_lora_context)


@flop_formula(_lora_up)
def _lora_up_flops(
    x,
    payload,
    scales,
    offsets,
    amax,
    denominator,
    order,
    slots,
    a,
    grad_dtype,
    block_scaled_mx,
    need_x,
    need_a,
    out_val=None,
):
    return expert_projection_flops(
        order.numel(), x.shape[1], payload.shape[1] + a.shape[1]
    )


@torch.library.custom_op("mlops::block_scaled_mxfp8_expert_linear", mutates_args=())
def _scaled(
    x: torch.Tensor,
    payload: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    amax: torch.Tensor | None,
    denominator: torch.Tensor | None,
) -> torch.Tensor:
    from ...kernels.microscaling.product import native_product

    return native_product(
        x, payload, scales, offsets, amax, denominator, block_scaled_mx=True
    )


_scaled.register_fake(_native_fake)
_scaled.register_autograd(_native_backward, setup_context=_native_setup)
flop_formula(_scaled)(_native_flops)


def _composed(
    x, payload, scales, offsets, amax, denominator, order, slots, keep_rows, adapter
):
    rows = x if order is None else dispatch_rows(x, order, slots)
    y = _native(rows, payload, scales, offsets, amax, denominator)
    if adapter is not None:
        return grouped_linear(rows, adapter, offsets), y
    return rows if keep_rows else None, y


def _accelerated(
    x,
    payload,
    scales,
    offsets,
    amax,
    denominator,
    order,
    slots,
    keep_rows,
    adapter,
    *,
    block_scaled_mx=False,
):
    if adapter is not None:
        return _lora_up(
            x,
            payload,
            scales,
            offsets,
            amax,
            denominator,
            order,
            slots,
            adapter,
            weight_gradient_dtype(),
            block_scaled_mx,
            torch.is_grad_enabled() and x.requires_grad,
            torch.is_grad_enabled() and adapter.requires_grad,
        )
    if order is not None:
        rows, y = _routed(
            x,
            payload,
            scales,
            offsets,
            amax,
            denominator,
            order,
            slots,
            keep_rows,
            block_scaled_mx,
        )
        return rows if keep_rows else None, y
    op = _scaled if block_scaled_mx and amax is None else _native
    return None, op(x, payload, scales, offsets, amax, denominator)


def _block_scaled(*args):
    return _accelerated(*args, block_scaled_mx=True)


def _compatible(x, payload, *args, surface, **kwargs):
    if x.device.type == "cpu":
        return SupportResult.yes()
    if not checkpoint_cuda_available(x.device, payload.dtype):
        return SupportResult.no(
            "checkpoint NVFP4 needs SM90+, MXFP8 needs SM89+, and both need Triton; "
            "choose auto or bf16 expert computation to use decoded grouped GEMMs"
        )
    return SupportResult.yes()


def _target(major, minor):
    def supports(x, payload, *args, surface, **kwargs):
        if not x.is_cuda or torch.cuda.get_device_capability(x.device) != (
            major,
            minor,
        ):
            return SupportResult.no(f"requires SM{major}{minor}")
        return _compatible(x, payload, *args, surface=surface, **kwargs)

    return supports


def _register(name, priority, supports, apply):
    return register_implementation(
        Implementation(
            operation="microscaled_expert_linear",
            implementation_id=f"builtin.microscaled_expert_linear.{name}",
            provider="builtin",
            priority=priority,
            deterministic=False,
            supports=supports,
            apply=apply,
        )
    )


COMPOSED = _register("composed", 20, _compatible, _composed)
SM90 = _register("sm90", 100, _target(9, 0), _accelerated)
SM120 = _register("sm120", 100, _target(12, 0), _accelerated)
# The public SM120 reference accumulates decoded MXFP8 operands with BF16 MMA.
# Native MXFP8 MMA has distinct rounding and is an explicit implementation choice.
SM120_BLOCK_SCALED = _register("sm120_block_scaled", 10, _target(12, 0), _block_scaled)
