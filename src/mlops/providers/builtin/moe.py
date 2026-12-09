"""Package-owned routed-MoE implementation using grouped GEMM kernels."""

from __future__ import annotations

import torch

from ...dispatch import logical_costs as logical
from ...dispatch.context import weight_gradient_dtype
from ...dispatch.costs import flop_formula
from ...dispatch.registry import Implementation, SupportResult, register_implementation
from ...kernels.moe_router import current_route_weight_precision
from ..expert_weights import (
    bf16_compute_support,
    builtin_compute_support,
    dequantize_expert_weights,
    has_block_experts,
)
from ..moe_common import (
    backward_routed,
    forward_routed,
    requested,
    skipped_gradient,
)


def supports(
    h2,
    residual,
    router_weight,
    w13_experts,
    w2_experts,
    *,
    surface,
    top_k,
    routing_mode,
    router_bias=None,
    n_group=1,
    topk_group=1,
    routed_scaling=1.0,
    lengths=None,
    compute_precision=None,
    **_kwargs,
):
    del routing_mode, router_bias, n_group, topk_group, routed_scaling
    support = builtin_compute_support if surface == "semantic" else bf16_compute_support
    refusal = support(compute_precision, w13_experts, w2_experts)
    if refusal is not None:
        return SupportResult.no(refusal)
    tensors = (h2, residual, router_weight, w13_experts, w2_experts)
    if not all(isinstance(value, torch.Tensor) for value in tensors):
        return SupportResult.no("MoE core arguments must be tensors")
    if h2.shape != residual.shape:
        return SupportResult.no("h2 and residual must have equal shape")
    width = h2.shape[-1]
    if router_weight.ndim != 2 or router_weight.shape[1] != width:
        return SupportResult.no("router_weight must have shape [experts, width]")
    experts = router_weight.shape[0]
    if w13_experts.ndim != 3 or w2_experts.ndim != 3:
        return SupportResult.no("expert weights must have shape [experts, out, in]")
    if w13_experts.shape[0] != experts or w2_experts.shape[0] != experts:
        return SupportResult.no("router and expert counts differ")
    expert_width = w2_experts.shape[2]
    if (
        w13_experts.shape[1] != 2 * expert_width
        or w13_experts.shape[2] != width
        or w2_experts.shape[1] != width
    ):
        return SupportResult.no(
            "expert weights must be w13 [experts, 2 * expert_width, width] and "
            "w2 [experts, width, expert_width]"
        )
    if not 0 < int(top_k) <= experts:
        return SupportResult.no("top_k must be within the expert count")
    rows = h2.numel() // h2.shape[-1]
    normalized = (rows,) if lengths is None else tuple(int(value) for value in lengths)
    if sum(normalized) != rows:
        return SupportResult.no("lengths must cover all hidden rows")
    return SupportResult.yes()


def forward(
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
    weight_precision="float32",
    swiglu_implementation="builtin.packed_swiglu.triton",
    swiglu_limit=None,
):
    swiglu_variant = (
        "triton_legacy" if swiglu_implementation.endswith("triton_legacy") else "triton"
    )
    return forward_routed(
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
        weight_precision=weight_precision,
        swiglu_variant=swiglu_variant,
        swiglu_limit=swiglu_limit,
    )


def backward(*args, swiglu_implementation="builtin.packed_swiglu.triton", **kwargs):
    swiglu_variant = (
        "triton_legacy" if swiglu_implementation.endswith("triton_legacy") else "triton"
    )
    return backward_routed(*args, swiglu_variant=swiglu_variant, **kwargs)


@torch.library.custom_op("mlops::moe_builtin_grouped_gemm_fwd", mutates_args=())
def _forward_op(
    h2: torch.Tensor,
    residual: torch.Tensor,
    router_weight: torch.Tensor,
    w13_experts: torch.Tensor,
    w2_experts: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int,
    routing_mode: str,
    n_group: int,
    topk_group: int,
    routed_scaling: float,
    lengths: list[int],
    weight_precision: str,
    weight_grad_dtype: torch.dtype | None,
    swiglu_limit: float | None,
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
    torch.Tensor,
]:
    return forward(
        h2,
        residual,
        router_weight,
        w13_experts,
        w2_experts,
        top_k=top_k,
        routing_mode=routing_mode,
        router_bias=None if router_bias.numel() == 0 else router_bias,
        n_group=n_group,
        topk_group=topk_group,
        routed_scaling=routed_scaling,
        lengths=lengths,
        weight_precision=weight_precision,
        swiglu_limit=swiglu_limit,
    )


@_forward_op.register_fake
def _forward_fake(
    h2,
    residual,
    router_weight,
    w13_experts,
    w2_experts,
    router_bias,
    top_k,
    routing_mode,
    n_group,
    topk_group,
    routed_scaling,
    lengths,
    weight_precision,
    weight_grad_dtype,
    swiglu_limit,
):
    del weight_grad_dtype, swiglu_limit
    del residual, w2_experts, router_bias, routing_mode, n_group, topk_group
    del routed_scaling, lengths
    rows = h2.numel() // h2.shape[-1]
    experts = router_weight.shape[0]
    assignments = rows * int(top_k)
    return (
        torch.empty_like(h2),
        torch.empty((), dtype=torch.float32, device=h2.device),
        torch.empty(experts, dtype=torch.int64, device=h2.device),
        torch.empty(experts, dtype=torch.float32, device=h2.device),
        torch.empty((rows, experts), dtype=torch.float32, device=h2.device),
        torch.empty(
            (rows, int(top_k)),
            dtype=(
                torch.float32 if weight_precision == "float32" else router_weight.dtype
            ),
            device=h2.device,
        ),
        torch.empty((rows, int(top_k)), dtype=torch.int32, device=h2.device),
        torch.empty(assignments, dtype=torch.int32, device=h2.device),
        torch.empty(experts + 1, dtype=torch.int32, device=h2.device),
        torch.empty((rows, int(top_k)), dtype=torch.int32, device=h2.device),
        torch.empty(
            (assignments, w13_experts.shape[1]), dtype=h2.dtype, device=h2.device
        ),
    )


@torch.library.custom_op("mlops::moe_builtin_grouped_gemm_bwd", mutates_args=())
def _backward_op(
    grad_output: torch.Tensor,
    grad_aux: torch.Tensor,
    grad_probability_sum: torch.Tensor,
    h2: torch.Tensor,
    router_weight: torch.Tensor,
    w13_experts: torch.Tensor,
    w2_experts: torch.Tensor,
    logits: torch.Tensor,
    route_weights: torch.Tensor,
    route_ids: torch.Tensor,
    order: torch.Tensor,
    offsets: torch.Tensor,
    slots: torch.Tensor,
    h13: torch.Tensor,
    top_k: int,
    routing_mode: str,
    lengths: list[int],
    weight_grad_dtype: torch.dtype | None,
    swiglu_limit: float | None,
    need_router: bool,
    need_w13: bool,
    need_w2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return backward(
        grad_output,
        grad_aux,
        grad_probability_sum,
        h2,
        router_weight,
        w13_experts,
        w2_experts,
        logits,
        route_weights,
        route_ids,
        order,
        offsets,
        slots,
        h13,
        top_k=top_k,
        routing_mode=routing_mode,
        lengths=lengths,
        weight_grad_dtype=weight_grad_dtype,
        swiglu_implementation="builtin.packed_swiglu.triton",
        swiglu_limit=swiglu_limit,
        need_router=need_router,
        need_w13=need_w13,
        need_w2=need_w2,
    )


@_backward_op.register_fake
def _backward_fake(
    grad_output,
    grad_aux,
    grad_probability_sum,
    h2,
    router_weight,
    w13_experts,
    w2_experts,
    logits,
    route_weights,
    route_ids,
    order,
    offsets,
    slots,
    h13,
    top_k,
    routing_mode,
    lengths,
    weight_grad_dtype,
    swiglu_limit,
    need_router,
    need_w13,
    need_w2,
):
    del grad_aux, grad_probability_sum, logits, route_weights, route_ids
    del order, offsets, slots, h13, top_k, routing_mode, lengths, swiglu_limit
    return (
        torch.empty_like(h2),
        torch.empty_like(grad_output),
        torch.empty_like(router_weight, dtype=weight_grad_dtype)
        if need_router
        else skipped_gradient(router_weight, weight_grad_dtype),
        torch.empty_like(w13_experts, dtype=weight_grad_dtype)
        if need_w13
        else skipped_gradient(w13_experts, weight_grad_dtype),
        torch.empty_like(w2_experts, dtype=weight_grad_dtype)
        if need_w2
        else skipped_gradient(w2_experts, weight_grad_dtype),
    )


@flop_formula(_forward_op)
def _forward_flops(
    h2,
    residual,
    router_weight,
    w13_experts,
    w2_experts,
    router_bias,
    top_k,
    *_rest,
    out_val=None,
    **_kwargs,
):
    del router_bias, out_val
    return logical.moe(
        h2,
        residual,
        router_weight,
        w13_experts,
        w2_experts,
        top_k=top_k,
        entrypoint="forward",
    ).logical_flops


@flop_formula(_backward_op)
def _backward_flops(
    grad_output,
    grad_aux,
    grad_probability_sum,
    h2,
    router_weight,
    w13_experts,
    w2_experts,
    logits,
    route_weights,
    route_ids,
    order,
    offsets,
    slots,
    h13,
    top_k,
    *_rest,
    out_val=None,
    **_kwargs,
):
    del grad_aux, grad_probability_sum, logits, route_weights, route_ids
    del order, offsets, slots, h13, out_val
    return logical.moe(
        h2,
        grad_output,
        router_weight,
        w13_experts,
        w2_experts,
        top_k=top_k,
        entrypoint="backward",
    ).logical_flops


def _setup_context(ctx, inputs, output):
    (
        h2,
        _residual,
        router_weight,
        w13_experts,
        w2_experts,
        _router_bias,
        top_k,
        routing_mode,
        _n_group,
        _topk_group,
        _routed_scaling,
        lengths,
        _weight_precision,
        weight_grad_dtype,
        swiglu_limit,
    ) = inputs
    (
        _result,
        _aux,
        counts,
        _probability_sum,
        logits,
        route_weights,
        route_ids,
        order,
        offsets,
        slots,
        h13,
    ) = output
    ctx.save_for_backward(
        h2,
        router_weight,
        w13_experts,
        w2_experts,
        logits,
        route_weights,
        route_ids,
        order,
        offsets,
        slots,
        h13,
    )
    ctx.top_k = int(top_k)
    ctx.routing_mode = routing_mode
    ctx.lengths = list(lengths)
    ctx.weight_grad_dtype = weight_grad_dtype
    ctx.swiglu_limit = swiglu_limit
    ctx.mark_non_differentiable(
        counts, logits, route_weights, route_ids, order, offsets, slots, h13
    )


def _autograd_backward(
    ctx,
    grad_output,
    grad_aux,
    _grad_counts,
    grad_probability_sum,
    _grad_logits,
    _grad_route_weights,
    _grad_route_ids,
    _grad_order,
    _grad_offsets,
    _grad_slots,
    _grad_h13,
):
    saved_tensors = ctx.saved_tensors
    h2, router_weight = saved_tensors[:2]
    if grad_aux is None:
        grad_aux = torch.zeros((), dtype=torch.float32, device=h2.device)
    if grad_probability_sum is None:
        grad_probability_sum = torch.zeros(
            router_weight.shape[0], dtype=torch.float32, device=h2.device
        )
    # Inputs: h2, residual, router_weight, w13_experts, w2_experts, ...
    needs = ctx.needs_input_grad
    grad_h2, grad_residual, grad_router, grad_w13, grad_w2 = _backward_op(
        grad_output,
        grad_aux,
        grad_probability_sum,
        *saved_tensors,
        ctx.top_k,
        ctx.routing_mode,
        ctx.lengths,
        ctx.weight_grad_dtype,
        ctx.swiglu_limit,
        bool(needs[2]),
        bool(needs[3]),
        bool(needs[4]),
    )
    return (
        grad_h2,
        grad_residual,
        requested(grad_router, needs[2]),
        requested(grad_w13, needs[3]),
        requested(grad_w2, needs[4]),
        *([None] * 10),
    )


_forward_op.register_autograd(_autograd_backward, setup_context=_setup_context)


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
    from ...moe import _production_shared_base

    rows = h2.numel() // h2.shape[-1]
    normalized_lengths = (rows,) if lengths is None else tuple(int(x) for x in lengths)
    bias = (
        torch.empty(0, dtype=h2.dtype, device=h2.device)
        if router_bias is None
        else router_bias
    )
    base = _production_shared_base(
        h2,
        residual,
        shared_w13,
        shared_w2,
        shared_gate_weight,
        shared_mode,
        swiglu_limit,
    )
    if has_block_experts(w13_experts, w2_experts):
        from ...lora.experts import grouped_experts

        return grouped_experts(
            h2,
            base,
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
            swiglu_limit=swiglu_limit,
            compute_precision=compute_precision,
        )
    refusal = bf16_compute_support(compute_precision, w13_experts, w2_experts)
    if refusal is not None:
        raise ValueError(refusal)
    w13_experts, w2_experts = dequantize_expert_weights(
        w13_experts, w2_experts, dtype=h2.dtype
    )
    outputs = _forward_op(
        h2,
        base,
        router_weight,
        w13_experts,
        w2_experts,
        bias,
        int(top_k),
        routing_mode,
        int(n_group),
        int(topk_group),
        float(routed_scaling),
        list(normalized_lengths),
        current_route_weight_precision(),
        weight_gradient_dtype(),
        None if swiglu_limit is None else float(swiglu_limit),
    )
    return outputs[:4]


IMPLEMENTATION = register_implementation(
    Implementation(
        operation="moe",
        implementation_id="builtin.moe.grouped_gemm",
        provider="builtin",
        priority=90,
        deterministic=True,
        supports=supports,
        apply=apply,
        forward=forward,
        backward=backward,
    )
)

__all__ = ["IMPLEMENTATION", "apply", "backward", "forward", "supports"]
