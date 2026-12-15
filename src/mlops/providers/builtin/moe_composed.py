"""Trace-visible routed-MoE composition with separate expert projections.

The public :func:`mlops.moe` operation remains unchanged.  This provider keeps
routing and the up projection separate from the
activation/down-projection/combine region so AOTAutograd can rematerialize the
former without replaying the latter.
"""

from __future__ import annotations

import torch

from ...dispatch import logical_costs as logical
from ...dispatch.context import weight_gradient_dtype
from ...dispatch.costs import flop_formula
from ...dispatch.registry import Implementation, SupportResult, register_implementation
from ...kernels.moe_dispatch import (
    combine,
    dispatch,
    dispatch_backward,
    row_dot,
    scale_rows_,
    sort_assignments,
)
from ...kernels.moe_grouped_gemm import (
    grouped_mm_dgrad,
    grouped_mm_forward,
    grouped_mm_wgrad,
)
from ...kernels.moe_router import current_route_weight_precision, route
from ...kernels.router import router_logits
from ...kernels.swiglu import (
    swiglu_packed_backward,
    swiglu_packed_backward_out,
    swiglu_packed_forward,
)
from ...lora.grouped import grouped_linear
from ...lora.routing import dispatch_rows, layout
from ...moe import _production_shared_base
from ..expert_weights import (
    bf16_compute_support,
    dequantize_expert_weights,
    has_block_experts,
)
from ..moe_common import (
    add_router_input_gradient_,
    requested,
    router_weight_gradient,
    routing_gradient,
    routing_statistics,
    skipped_gradient,
)
from ..routed_rows import route_tokens, summarize
from .moe import supports as common_support


def _supports(*args, surface, **kwargs):
    if surface == "explicit":
        return SupportResult.no(
            "trace-visible MoE composition is a semantic-only implementation"
        )
    return common_support(*args, surface=surface, **kwargs)


def _prepare_forward(
    h2,
    router_weight,
    w13_experts,
    router_bias,
    *,
    top_k,
    routing_mode,
    n_group,
    topk_group,
    routed_scaling,
    lengths,
    weight_precision,
):
    """Route and compute ``h13``, the final value needed before expert down."""
    rows = h2.numel() // h2.shape[-1]
    normalized_lengths = tuple(int(length) for length in lengths)
    if (
        not normalized_lengths
        or any(length <= 0 for length in normalized_lengths)
        or sum(normalized_lengths) != rows
    ):
        raise ValueError("MoE lengths must be positive and cover every hidden row")

    with torch.no_grad():
        h2_flat = h2.reshape(-1, h2.shape[-1]).contiguous()
        logits = router_logits(h2_flat, router_weight)
        route_weights, route_ids = route(
            logits,
            int(top_k),
            str(routing_mode),
            bias=None if router_bias.numel() == 0 else router_bias,
            n_group=int(n_group),
            topk_group=int(topk_group),
            routed_scaling=float(routed_scaling),
            weight_precision=str(weight_precision),
        )
        order, offsets, slots = sort_assignments(route_ids, router_weight.shape[0])
        dispatched = dispatch(h2_flat, order, int(top_k))
        h13 = grouped_mm_forward(dispatched, w13_experts, offsets)

        aux, counts, probability_sum = routing_statistics(
            logits,
            route_ids,
            routing_mode=str(routing_mode),
            lengths=normalized_lengths,
            experts=router_weight.shape[0],
        )
        return (
            aux,
            counts,
            probability_sum,
            logits,
            route_weights,
            route_ids,
            order,
            offsets,
            slots,
            h13,
        )


def _prepare_backward(
    grad_aux,
    grad_probability_sum,
    grad_route_weights,
    grad_h13,
    h2,
    router_weight,
    w13_experts,
    logits,
    route_weights,
    route_ids,
    order,
    offsets,
    slots,
    *,
    top_k,
    routing_mode,
    lengths,
    weight_grad_dtype=None,
    need_router=True,
    need_w13=True,
):
    """Return VJPs for the preparation region's differentiable inputs, the
    router's and the experts' at ``weight_grad_dtype`` (their own when
    ``None``); a weight nobody asked a gradient for gets a placeholder."""
    with torch.no_grad():
        original_shape = h2.shape
        h2_flat = h2.reshape(-1, h2.shape[-1])
        dispatched = dispatch(h2_flat, order, int(top_k))
        grad_w13 = (
            grouped_mm_wgrad(
                dispatched,
                grad_h13,
                offsets,
                tuple(w13_experts.shape),
                weight_grad_dtype,
            )
            if need_w13
            else skipped_gradient(w13_experts, weight_grad_dtype)
        )
        grad_dispatched = grouped_mm_dgrad(grad_h13, w13_experts, offsets)
        grad_h2 = dispatch_backward(grad_dispatched, slots)

        grad_logits = routing_gradient(
            grad_aux,
            grad_probability_sum,
            grad_route_weights,
            route_weights,
            route_ids,
            logits,
            routing_mode=str(routing_mode),
            lengths=lengths,
        )
        grad_logits_storage = grad_logits.to(logits.dtype)
        grad_router = (
            router_weight_gradient(
                grad_logits_storage,
                h2_flat,
                router_weight,
                weight_grad_dtype,
            )
            if need_router
            else skipped_gradient(router_weight, weight_grad_dtype)
        )
        add_router_input_gradient_(grad_h2, grad_logits_storage, router_weight)
        return grad_h2.reshape(original_shape), grad_router, grad_w13


def _finish_forward(
    h13,
    w2_experts,
    route_weights,
    offsets,
    slots,
    residual,
    swiglu_limit=None,
):
    """Apply expert activation/down projection and combine with the residual."""
    with torch.no_grad():
        activated = swiglu_packed_forward(h13, limit=swiglu_limit)
        expert_output = grouped_mm_forward(activated, w2_experts, offsets)
        return combine(
            expert_output,
            slots,
            route_weights,
            residual.reshape(-1, residual.shape[-1]).contiguous(),
        ).reshape_as(residual)


def _finish_backward(
    grad_output,
    h13,
    w2_experts,
    route_weights,
    order,
    offsets,
    slots,
    *,
    top_k,
    grad_h13_destination=None,
    weight_grad_dtype=None,
    need_w2=True,
    swiglu_limit=None,
):
    """Return VJPs for ``h13``, expert-down weights, routes, and residual, the
    weights' at ``weight_grad_dtype`` (their own when ``None``); ``w2`` gets a
    placeholder when nobody asked for its gradient."""
    with torch.no_grad():
        grad_output_flat = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        dispatched_grad = dispatch(grad_output_flat, order, int(top_k))
        activated = swiglu_packed_forward(h13, limit=swiglu_limit)
        grad_activated = grouped_mm_dgrad(dispatched_grad, w2_experts, offsets)
        grad_weight_slot = row_dot(grad_activated, activated)
        grad_route_weights = (
            grad_weight_slot[slots.reshape(-1).long()]
            .view_as(route_weights)
            .contiguous()
        )

        route_scale = route_weights.reshape(-1)[order.long()].float().contiguous()
        if need_w2:
            scale_rows_(dispatched_grad, route_scale)
            grad_w2 = grouped_mm_wgrad(
                activated,
                dispatched_grad,
                offsets,
                tuple(w2_experts.shape),
                weight_grad_dtype,
            )
        else:
            grad_w2 = skipped_gradient(w2_experts, weight_grad_dtype)
        scale_rows_(grad_activated, route_scale)
        if grad_h13_destination is None:
            grad_h13 = swiglu_packed_backward(
                grad_activated, h13, variant="triton", limit=swiglu_limit
            )
        else:
            grad_h13 = swiglu_packed_backward_out(
                grad_activated,
                h13,
                grad_h13_destination,
                variant="triton",
                limit=swiglu_limit,
            )
        return grad_h13, grad_w2, grad_route_weights, grad_output.clone()


@torch.library.custom_op("mlops::moe_builtin_grouped_gemm_prepare_fwd", mutates_args=())
def _prepare_op(
    h2: torch.Tensor,
    router_weight: torch.Tensor,
    w13_experts: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int,
    routing_mode: str,
    n_group: int,
    topk_group: int,
    routed_scaling: float,
    lengths: list[int],
    weight_precision: str,
    weight_grad_dtype: torch.dtype | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    del weight_grad_dtype
    return _prepare_forward(
        h2,
        router_weight,
        w13_experts,
        router_bias,
        top_k=top_k,
        routing_mode=routing_mode,
        n_group=n_group,
        topk_group=topk_group,
        routed_scaling=routed_scaling,
        lengths=lengths,
        weight_precision=weight_precision,
    )


@_prepare_op.register_fake
def _prepare_fake(
    h2,
    router_weight,
    w13_experts,
    router_bias,
    top_k,
    routing_mode,
    n_group,
    topk_group,
    routed_scaling,
    lengths,
    weight_precision,
    weight_grad_dtype,
):
    del router_bias, routing_mode, n_group, topk_group, routed_scaling, lengths
    del weight_grad_dtype
    rows = h2.numel() // h2.shape[-1]
    experts = router_weight.shape[0]
    assignments = rows * int(top_k)
    route_dtype = torch.float32 if weight_precision == "float32" else h2.dtype
    return (
        torch.empty((), dtype=torch.float32, device=h2.device),
        torch.empty(experts, dtype=torch.int64, device=h2.device),
        torch.empty(experts, dtype=torch.float32, device=h2.device),
        torch.empty((rows, experts), dtype=torch.float32, device=h2.device),
        torch.empty((rows, int(top_k)), dtype=route_dtype, device=h2.device),
        torch.empty((rows, int(top_k)), dtype=torch.int32, device=h2.device),
        torch.empty(assignments, dtype=torch.int32, device=h2.device),
        torch.empty(experts + 1, dtype=torch.int32, device=h2.device),
        torch.empty((rows, int(top_k)), dtype=torch.int32, device=h2.device),
        torch.empty(
            (assignments, w13_experts.shape[1]), dtype=h2.dtype, device=h2.device
        ),
    )


@torch.library.custom_op("mlops::moe_builtin_grouped_gemm_prepare_bwd", mutates_args=())
def _prepare_backward_op(
    grad_aux: torch.Tensor,
    grad_probability_sum: torch.Tensor,
    grad_route_weights: torch.Tensor,
    grad_h13: torch.Tensor,
    h2: torch.Tensor,
    router_weight: torch.Tensor,
    w13_experts: torch.Tensor,
    logits: torch.Tensor,
    route_weights: torch.Tensor,
    route_ids: torch.Tensor,
    order: torch.Tensor,
    offsets: torch.Tensor,
    slots: torch.Tensor,
    top_k: int,
    routing_mode: str,
    lengths: list[int],
    weight_grad_dtype: torch.dtype | None,
    need_router: bool,
    need_w13: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _prepare_backward(
        grad_aux,
        grad_probability_sum,
        grad_route_weights,
        grad_h13,
        h2,
        router_weight,
        w13_experts,
        logits,
        route_weights,
        route_ids,
        order,
        offsets,
        slots,
        top_k=top_k,
        routing_mode=routing_mode,
        lengths=lengths,
        weight_grad_dtype=weight_grad_dtype,
        need_router=need_router,
        need_w13=need_w13,
    )


@_prepare_backward_op.register_fake
def _prepare_backward_fake(
    grad_aux,
    grad_probability_sum,
    grad_route_weights,
    grad_h13,
    h2,
    router_weight,
    w13_experts,
    logits,
    route_weights,
    route_ids,
    order,
    offsets,
    slots,
    top_k,
    routing_mode,
    lengths,
    weight_grad_dtype,
    need_router,
    need_w13,
):
    del (
        grad_aux,
        grad_probability_sum,
        grad_route_weights,
        grad_h13,
        logits,
        route_weights,
        route_ids,
        order,
        offsets,
        slots,
        top_k,
        routing_mode,
        lengths,
    )
    return (
        torch.empty_like(h2),
        torch.empty_like(router_weight, dtype=weight_grad_dtype)
        if need_router
        else skipped_gradient(router_weight, weight_grad_dtype),
        torch.empty_like(w13_experts, dtype=weight_grad_dtype)
        if need_w13
        else skipped_gradient(w13_experts, weight_grad_dtype),
    )


@flop_formula(_prepare_op)
def _prepare_flops(
    h2, router_weight, w13_experts, router_bias, top_k, *_rest, out_val=None, **_kwargs
):
    del router_bias, out_val
    return logical.moe_prepare(
        h2, router_weight, w13_experts, top_k=top_k, entrypoint="forward"
    ).logical_flops


@flop_formula(_prepare_backward_op)
def _prepare_backward_flops(
    grad_aux,
    grad_probability_sum,
    grad_route_weights,
    grad_h13,
    h2,
    router_weight,
    w13_experts,
    logits,
    route_weights,
    route_ids,
    order,
    offsets,
    slots,
    top_k,
    *_rest,
    out_val=None,
    **_kwargs,
):
    del grad_aux, grad_probability_sum, grad_route_weights, grad_h13, logits
    del route_weights, route_ids, order, offsets, slots, out_val
    return logical.moe_prepare(
        h2, router_weight, w13_experts, top_k=top_k, entrypoint="backward"
    ).logical_flops


def _prepare_context(ctx, inputs, output):
    (
        h2,
        router_weight,
        w13_experts,
        _router_bias,
        top_k,
        routing_mode,
        _n_group,
        _topk_group,
        _routed_scaling,
        lengths,
        _weight_precision,
        weight_grad_dtype,
    ) = inputs
    (
        _aux,
        counts,
        _probability_sum,
        logits,
        route_weights,
        route_ids,
        order,
        offsets,
        slots,
        _h13,
    ) = output
    ctx.save_for_backward(
        h2,
        router_weight,
        w13_experts,
        logits,
        route_weights,
        route_ids,
        order,
        offsets,
        slots,
    )
    ctx.top_k = int(top_k)
    ctx.routing_mode = routing_mode
    ctx.lengths = list(lengths)
    ctx.weight_grad_dtype = weight_grad_dtype
    ctx.mark_non_differentiable(counts, logits, route_ids, order, offsets, slots)


def _prepare_autograd_backward(
    ctx,
    grad_aux,
    _grad_counts,
    grad_probability_sum,
    _grad_logits,
    grad_route_weights,
    _grad_route_ids,
    _grad_order,
    _grad_offsets,
    _grad_slots,
    grad_h13,
):
    # Non-reentrant activation checkpointing releases saved tensors on unpack.
    # Retain this tuple for the kernel call instead of unpacking it twice.
    saved_tensors = ctx.saved_tensors
    h2, router_weight, w13_experts, _logits, route_weights, *_ = saved_tensors
    if grad_aux is None:
        grad_aux = torch.zeros((), dtype=torch.float32, device=h2.device)
    if grad_probability_sum is None:
        grad_probability_sum = torch.zeros(
            router_weight.shape[0], dtype=torch.float32, device=h2.device
        )
    if grad_route_weights is None:
        grad_route_weights = torch.zeros_like(route_weights)
    if grad_h13 is None:
        grad_h13 = torch.zeros(
            (route_weights.numel(), w13_experts.shape[1]),
            dtype=h2.dtype,
            device=h2.device,
        )
    # Inputs: h2, router_weight, w13_experts, router_bias, ...
    needs = ctx.needs_input_grad
    grad_h2, grad_router, grad_w13 = _prepare_backward_op(
        grad_aux,
        grad_probability_sum,
        grad_route_weights,
        grad_h13,
        *saved_tensors,
        ctx.top_k,
        ctx.routing_mode,
        ctx.lengths,
        ctx.weight_grad_dtype,
        bool(needs[1]),
        bool(needs[2]),
    )
    return (
        grad_h2,
        requested(grad_router, needs[1]),
        requested(grad_w13, needs[2]),
        *([None] * 9),
    )


_prepare_op.register_autograd(
    _prepare_autograd_backward, setup_context=_prepare_context
)


@torch.library.custom_op("mlops::moe_builtin_grouped_gemm_finish_fwd", mutates_args=())
def _finish_op(
    h13: torch.Tensor,
    w2_experts: torch.Tensor,
    route_weights: torch.Tensor,
    order: torch.Tensor,
    offsets: torch.Tensor,
    slots: torch.Tensor,
    residual: torch.Tensor,
    top_k: int,
    weight_grad_dtype: torch.dtype | None,
    swiglu_limit: float | None,
) -> torch.Tensor:
    del order, top_k, weight_grad_dtype
    return _finish_forward(
        h13, w2_experts, route_weights, offsets, slots, residual, swiglu_limit
    )


@_finish_op.register_fake
def _finish_fake(
    h13,
    w2_experts,
    route_weights,
    order,
    offsets,
    slots,
    residual,
    top_k,
    weight_grad_dtype,
    swiglu_limit,
):
    del h13, w2_experts, route_weights, order, offsets, slots, top_k
    del weight_grad_dtype, swiglu_limit
    return torch.empty_like(residual)


@torch.library.custom_op("mlops::moe_builtin_grouped_gemm_finish_bwd", mutates_args=())
def _finish_backward_op(
    grad_output: torch.Tensor,
    h13: torch.Tensor,
    w2_experts: torch.Tensor,
    route_weights: torch.Tensor,
    order: torch.Tensor,
    offsets: torch.Tensor,
    slots: torch.Tensor,
    top_k: int,
    weight_grad_dtype: torch.dtype | None,
    swiglu_limit: float | None,
    need_w2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _finish_backward(
        grad_output,
        h13,
        w2_experts,
        route_weights,
        order,
        offsets,
        slots,
        top_k=top_k,
        weight_grad_dtype=weight_grad_dtype,
        need_w2=need_w2,
        swiglu_limit=swiglu_limit,
    )


@_finish_backward_op.register_fake
def _finish_backward_fake(
    grad_output,
    h13,
    w2_experts,
    route_weights,
    order,
    offsets,
    slots,
    top_k,
    weight_grad_dtype,
    swiglu_limit,
    need_w2,
):
    del order, offsets, slots, top_k, swiglu_limit
    return (
        torch.empty_like(h13),
        torch.empty_like(w2_experts, dtype=weight_grad_dtype)
        if need_w2
        else skipped_gradient(w2_experts, weight_grad_dtype),
        torch.empty_like(route_weights),
        torch.empty_like(grad_output),
    )


@torch.library.custom_op(
    "mlops::moe_builtin_grouped_gemm_finish_bwd_donate_h13",
    mutates_args=("h13",),
)
def _finish_backward_donate_h13_op(
    grad_output: torch.Tensor,
    h13: torch.Tensor,
    w2_experts: torch.Tensor,
    route_weights: torch.Tensor,
    order: torch.Tensor,
    offsets: torch.Tensor,
    slots: torch.Tensor,
    top_k: int,
    weight_grad_dtype: torch.dtype | None,
    swiglu_limit: float | None,
    need_w2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deployment-only VJP that donates a proven-dead ``h13`` allocation.

    The ordinary autograd operator above remains functional and supports
    retained/repeated backward.  A compiler may select this lower-level ABI
    only after proving that ``h13`` has no later value consumer.  The mutated
    tensor then contains ``grad_h13``; the three returned values correspond to
    the remaining functional results.
    """
    _grad_h13, grad_w2, grad_route_weights, grad_residual = _finish_backward(
        grad_output,
        h13,
        w2_experts,
        route_weights,
        order,
        offsets,
        slots,
        top_k=top_k,
        grad_h13_destination=h13,
        weight_grad_dtype=weight_grad_dtype,
        need_w2=need_w2,
        swiglu_limit=swiglu_limit,
    )
    return grad_w2, grad_route_weights, grad_residual


@_finish_backward_donate_h13_op.register_fake
def _finish_backward_donate_h13_fake(
    grad_output,
    h13,
    w2_experts,
    route_weights,
    order,
    offsets,
    slots,
    top_k,
    weight_grad_dtype,
    swiglu_limit,
    need_w2,
):
    del h13, order, offsets, slots, top_k, swiglu_limit
    return (
        torch.empty_like(w2_experts, dtype=weight_grad_dtype)
        if need_w2
        else skipped_gradient(w2_experts, weight_grad_dtype),
        torch.empty_like(route_weights),
        torch.empty_like(grad_output),
    )


@flop_formula(_finish_op)
def _finish_flops(h13, w2_experts, *_rest, out_val=None, **_kwargs):
    del out_val
    return logical.moe_finish(h13, w2_experts, entrypoint="forward").logical_flops


# Donating h13 changes where the gradient is written, not what is computed.
@flop_formula(_finish_backward_op, _finish_backward_donate_h13_op)
def _finish_backward_flops(
    grad_output, h13, w2_experts, *_rest, out_val=None, **_kwargs
):
    del grad_output, out_val
    return logical.moe_finish(h13, w2_experts, entrypoint="backward").logical_flops


def _finish_context(ctx, inputs, output):
    del output
    (
        h13,
        w2_experts,
        route_weights,
        order,
        offsets,
        slots,
        _residual,
        top_k,
        weight_grad_dtype,
        swiglu_limit,
    ) = inputs
    ctx.save_for_backward(h13, w2_experts, route_weights, order, offsets, slots)
    ctx.top_k = int(top_k)
    ctx.weight_grad_dtype = weight_grad_dtype
    ctx.swiglu_limit = swiglu_limit


def _finish_autograd_backward(ctx, grad_output):
    # Inputs: h13, w2_experts, route_weights, order, offsets, slots, residual, ...
    needs = ctx.needs_input_grad
    gradients = _finish_backward_op(
        grad_output,
        *ctx.saved_tensors,
        ctx.top_k,
        ctx.weight_grad_dtype,
        ctx.swiglu_limit,
        bool(needs[1]),
    )
    grad_h13, grad_w2, grad_route_weights, grad_residual = gradients
    return (
        grad_h13,
        requested(grad_w2, needs[1]),
        grad_route_weights,
        None,
        None,
        None,
        grad_residual,
        None,
        None,
        None,
    )


_finish_op.register_autograd(_finish_autograd_backward, setup_context=_finish_context)


def apply(
    h2,
    residual,
    router_weight,
    w13_experts,
    w2_experts,
    *,
    top_k,
    routing_mode,
    router_bias=None,
    n_group=1,
    topk_group=1,
    routed_scaling=1.0,
    lengths=None,
    shared_w13=None,
    shared_w2=None,
    shared_gate_weight=None,
    shared_mode="add",
    compute_precision=None,
    swiglu_limit=None,
):
    if has_block_experts(w13_experts, w2_experts):
        from .moe import apply as grouped

        return grouped(
            h2,
            residual,
            router_weight,
            w13_experts,
            w2_experts,
            top_k=top_k,
            routing_mode=routing_mode,
            router_bias=router_bias,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling=routed_scaling,
            lengths=lengths,
            shared_w13=shared_w13,
            shared_w2=shared_w2,
            shared_gate_weight=shared_gate_weight,
            shared_mode=shared_mode,
            compute_precision=compute_precision,
            swiglu_limit=swiglu_limit,
        )
    refusal = bf16_compute_support(compute_precision, w13_experts, w2_experts)
    if refusal is not None:
        raise ValueError(refusal)
    w13_experts, w2_experts = dequantize_expert_weights(
        w13_experts, w2_experts, dtype=h2.dtype
    )
    grad_dtype = weight_gradient_dtype()
    base = _production_shared_base(
        h2,
        residual,
        shared_w13,
        shared_w2,
        shared_gate_weight,
        shared_mode,
        swiglu_limit,
    )
    # Batch-balanced BF16 routes have additive token statistics.
    # Preserve the segment-aware or quantized preparation otherwise.
    split_routing = h2.dtype == torch.bfloat16 and routing_mode != "sigmoid_noaux_tc"
    if split_routing:
        flat = h2.reshape(-1, h2.shape[-1]).contiguous()
        logits, route_weights, ids = route_tokens(
            flat,
            router_weight,
            top_k=top_k,
            routing_mode=routing_mode,
            router_bias=router_bias,
            n_group=n_group,
            topk_group=topk_group,
            routed_scaling=routed_scaling,
            lengths=lengths,
        )
        order, offsets, slots = layout(ids, router_weight.shape[0])
        dispatched = dispatch_rows(flat, order, slots)
        h13 = grouped_linear(dispatched, w13_experts, offsets)
    else:
        rows = h2.numel() // h2.shape[-1]
        normalized_lengths = (
            (rows,) if lengths is None else tuple(int(x) for x in lengths)
        )
        bias = (
            torch.empty(0, dtype=h2.dtype, device=h2.device)
            if router_bias is None
            else router_bias
        )
        (
            aux,
            counts,
            probability_sum,
            _logits,
            route_weights,
            _route_ids,
            order,
            offsets,
            slots,
            h13,
        ) = _prepare_op(
            h2,
            router_weight,
            w13_experts,
            bias,
            int(top_k),
            routing_mode,
            int(n_group),
            int(topk_group),
            float(routed_scaling),
            list(normalized_lengths),
            current_route_weight_precision(),
            grad_dtype,
        )
    output = _finish_op(
        h13,
        w2_experts,
        route_weights,
        order,
        offsets,
        slots,
        base,
        int(top_k),
        grad_dtype,
        None if swiglu_limit is None else float(swiglu_limit),
    )
    if split_routing:
        return output, *summarize(
            logits, ids, offsets, routing_mode=routing_mode, lengths=lengths
        )
    return output, aux, counts, probability_sum


IMPLEMENTATION = register_implementation(
    Implementation(
        operation="moe",
        implementation_id="builtin.moe.grouped_gemm_composed",
        provider="builtin",
        priority=100,
        deterministic=True,
        supports=_supports,
        apply=apply,
    )
)


__all__ = ["IMPLEMENTATION", "apply"]
