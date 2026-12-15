"""Token selection, dispatch, and statistics for base and adapted experts."""

import torch

from ..dispatch.context import weight_gradient_dtype
from ..dispatch.costs import flop_formula
from ..expert_parallel.parameters import BF16ComputeWeight, dispatch_bf16_storage
from ..kernels.moe_dispatch import (
    combine,
    combine_backward,
    dispatch,
    dispatch_backward,
    sort_assignments,
)
from ..kernels.moe_router import current_route_weight_precision, route, route_backward
from ..kernels.router import (
    router_input_gradient,
    router_logits,
    router_weight_gradient,
)


# Keep the original overload names for existing graphs. The optional
# gradient dtype is captured at dispatch, before tracing the backward.
@torch.library.custom_op("mlops::lora_router_logits", mutates_args=())
def _router_logits(
    hidden: torch.Tensor, weight: torch.Tensor, grad_dtype: torch.dtype | None = None
) -> torch.Tensor:
    return router_logits(hidden, weight)


@_router_logits.register_fake
def _router_logits_fake(hidden, weight, grad_dtype=None):
    return hidden.new_empty((hidden.shape[0], weight.shape[0]), dtype=torch.float32)


@torch.library.custom_op("mlops::lora_router_logits_bwd", mutates_args=())
def _router_logits_backward(
    grad: torch.Tensor,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    need_hidden: bool,
    need_weight: bool,
    grad_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    grad = grad.contiguous()
    return (
        router_input_gradient(grad, weight, hidden)
        if need_hidden
        else hidden.new_empty(0),
        router_weight_gradient(grad, hidden, grad_dtype or weight.dtype)
        if need_weight
        else weight.new_empty(0),
    )


@_router_logits_backward.register_fake
def _router_logits_backward_fake(
    grad, hidden, weight, need_hidden, need_weight, grad_dtype=None
):
    del grad
    return (
        torch.empty_like(hidden) if need_hidden else hidden.new_empty(0),
        torch.empty_like(weight, dtype=grad_dtype)
        if need_weight
        else weight.new_empty(0),
    )


def _router_logits_context(ctx, inputs, output):
    del output
    hidden, weight, grad_dtype = inputs
    ctx.save_for_backward(hidden, weight)
    ctx.grad_dtype = grad_dtype or weight.dtype


def _router_logits_autograd(ctx, grad):
    hidden, weight = ctx.saved_tensors
    need_hidden, need_weight = ctx.needs_input_grad[:2]
    grad_hidden, grad_weight = _router_logits_backward(
        grad, hidden, weight, bool(need_hidden), bool(need_weight), ctx.grad_dtype
    )
    return (
        grad_hidden if need_hidden else None,
        grad_weight if need_weight else None,
        None,
    )


_router_logits.register_torch_dispatch(BF16ComputeWeight, dispatch_bf16_storage)
_router_logits_backward.register_torch_dispatch(
    BF16ComputeWeight, dispatch_bf16_storage
)
_router_logits.register_autograd(
    _router_logits_autograd, setup_context=_router_logits_context
)


def routing_logits(hidden, weight):
    """`mlops.kernels.router`'s logits ``[rows, E]`` (operands at the
    activation's dtype, fp32 sums and output) as a traced graph keeps them:
    one operator, its backward registered."""
    return _router_logits(hidden, weight, weight_gradient_dtype())


@torch.library.custom_op("mlops::lora_route", mutates_args=())
def _route(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    mode: str,
    n_group: int,
    topk_group: int,
    routed_scaling: float,
    precision: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    return route(
        logits,
        top_k,
        mode,
        bias=None if bias.numel() == 0 else bias,
        n_group=n_group,
        topk_group=topk_group,
        routed_scaling=routed_scaling,
        weight_precision=precision,
    )


@_route.register_fake
def _route_fake(
    logits, bias, top_k, mode, n_group, topk_group, routed_scaling, precision
):
    del bias, mode, n_group, topk_group, routed_scaling
    shape = (logits.shape[0], top_k)
    return (
        logits.new_empty(
            shape, dtype=torch.float32 if precision == "float32" else logits.dtype
        ),
        logits.new_empty(shape, dtype=torch.int32),
    )


@torch.library.custom_op("mlops::lora_route_bwd", mutates_args=())
def _route_backward(
    grad: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    logits: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    return route_backward(grad, weights, ids, logits, mode).to(logits.dtype)


@_route_backward.register_fake
def _route_backward_fake(grad, weights, ids, logits, mode):
    return torch.empty_like(logits)


def _route_context(ctx, inputs, output):
    logits, _bias, _top_k, mode, *_ = inputs
    weights, ids = output
    ctx.save_for_backward(weights, ids, logits)
    ctx.mode = mode
    ctx.mark_non_differentiable(ids)


def _route_autograd(ctx, grad, _ids):
    # The correction bias only selects; no gradient reaches it.
    return (
        _route_backward(grad, *ctx.saved_tensors, ctx.mode),
        *([None] * 7),
    )


_route.register_autograd(_route_autograd, setup_context=_route_context)

# Static optional-consumer contract: backward must use forward's expert IDs
# and weights. Declaring it here needs no compiler import or provider list
# in the engine; an explicit user retention rule may still request replay.
torch.ops.mlops.lora_route.default.retain_for_backward = True


@torch.library.custom_op("mlops::lora_assignment_layout", mutates_args=())
def layout(
    ids: torch.Tensor, experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return sort_assignments(ids, experts)


@layout.register_fake
def _layout_fake(ids, experts):
    return (
        ids.new_empty((ids.numel(),), dtype=torch.int32),
        ids.new_empty((experts + 1,), dtype=torch.int32),
        torch.empty_like(ids, dtype=torch.int32),
    )


@torch.library.custom_op("mlops::lora_dispatch", mutates_args=())
def _dispatch(
    x: torch.Tensor, order: torch.Tensor, slots: torch.Tensor
) -> torch.Tensor:
    return dispatch(x, order, slots.shape[1])


@_dispatch.register_fake
def _dispatch_fake(x, order, slots):
    return x.new_empty((order.numel(), x.shape[1]))


@torch.library.custom_op("mlops::lora_dispatch_bwd", mutates_args=())
def _dispatch_backward(grad: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    return dispatch_backward(grad, slots)


@_dispatch_backward.register_fake
def _dispatch_backward_fake(grad, slots):
    return grad.new_empty((slots.shape[0], grad.shape[1]))


def _dispatch_context(ctx, inputs, output):
    ctx.save_for_backward(inputs[2])


def _dispatch_autograd(ctx, grad):
    return _dispatch_backward(grad, *ctx.saved_tensors), None, None


_dispatch.register_autograd(_dispatch_autograd, setup_context=_dispatch_context)


@torch.library.custom_op("mlops::lora_sum_rows", mutates_args=())
def sum_rows(y: torch.Tensor, order: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Sum expert assignment rows per token when the expert already applied its gate."""
    return dispatch_backward(y.contiguous(), slots.contiguous())


@sum_rows.register_fake
def _sum_rows_fake(y, order, slots):
    return _dispatch_backward_fake(y, slots)


def _sum_rows_context(ctx, inputs, output):
    _, order, slots = inputs
    ctx.save_for_backward(order, slots)


def _sum_rows_autograd(ctx, grad):
    return _dispatch(grad, *ctx.saved_tensors), None, None


sum_rows.register_autograd(_sum_rows_autograd, setup_context=_sum_rows_context)


@torch.library.custom_op("mlops::lora_combine", mutates_args=())
def _combine(
    y: torch.Tensor,
    order: torch.Tensor,
    slots: torch.Tensor,
    weights: torch.Tensor,
    residual: torch.Tensor | None,
) -> torch.Tensor:
    return combine(y, slots, weights, residual)


@_combine.register_fake
def _combine_fake(y, order, slots, weights, residual):
    if residual is None:
        return y.new_empty((slots.shape[0], y.shape[1]))
    return torch.empty_like(residual)


@torch.library.custom_op("mlops::lora_combine_bwd", mutates_args=())
def _combine_backward(
    grad: torch.Tensor,
    y: torch.Tensor,
    order: torch.Tensor,
    slots: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return combine_backward(grad, y, order, slots, weights)


@_combine_backward.register_fake
def _combine_backward_fake(grad, y, order, slots, weights):
    return torch.empty_like(y), torch.empty_like(weights)


def _combine_context(ctx, inputs, output):
    y, order, slots, weights, _ = inputs
    ctx.save_for_backward(y, order, slots, weights)


def _combine_autograd(ctx, grad):
    dy, dp = _combine_backward(grad, *ctx.saved_tensors)
    return dy, None, None, dp, grad if ctx.needs_input_grad[4] else None


_combine.register_autograd(_combine_autograd, setup_context=_combine_context)


def routing(
    logits, top_k, mode, *, bias=None, n_group=1, topk_group=1, routed_scaling=1.0
):
    """``(weights, ids)`` of `mlops.moe`'s routing: a softmax mode, or
    ``"sigmoid_noaux_tc"`` with its correction ``bias`` (selection only),
    expert groups and ``routed_scaling``."""
    return _route(
        logits,
        logits.new_empty(0) if bias is None else bias,
        int(top_k),
        mode,
        int(n_group),
        int(topk_group),
        float(routed_scaling),
        current_route_weight_precision(),
    )


def route_tokens(
    flat,
    router_weight,
    *,
    top_k,
    routing_mode,
    router_bias,
    n_group,
    topk_group,
    routed_scaling,
    lengths,
):
    """Keep selected IDs and scores in token order, independent of the GEMMs.

    The custom ops retain their original names for saved graph compatibility.
    Only the provider's permutation is local to a particular row slice.
    """
    if lengths is not None and (
        not lengths or min(lengths) <= 0 or sum(lengths) != flat.shape[0]
    ):
        raise ValueError("MoE lengths must be positive and cover every hidden row")
    logits = routing_logits(flat, router_weight)
    weights, ids = routing(
        logits,
        top_k,
        routing_mode,
        bias=router_bias,
        n_group=n_group,
        topk_group=topk_group,
        routed_scaling=routed_scaling,
    )
    return logits, weights, ids


@torch.library.custom_op("mlops::routing_counts", mutates_args=())
def routing_counts(offsets: torch.Tensor) -> torch.Tensor:
    """Counts in expert order, independent of the order of the routed rows."""
    return (offsets[1:] - offsets[:-1]).long()


@routing_counts.register_fake
def _counts_fake(offsets):
    return offsets.new_empty((offsets.shape[0] - 1,), dtype=torch.int64)


# The probability-sum cotangent uses the full-batch histogram even when
# backward rebuilds the permutation on just a subset of the tokens.
torch.ops.mlops.routing_counts.default.retain_for_backward = True


def statistics(logits, ids, offsets, *, routing_mode, lengths=None):
    """``(aux, counts, probability_sum)`` as `mlops.moe` reports them, in
    differentiable operations on ``logits``: the softmax modes balance the
    whole batch, ``"sigmoid_noaux_tc"`` every sequence of ``lengths`` (all
    rows one sequence when ``None``) on its own. Call after the last
    projection so the global reduction can follow the local row loop."""
    experts = logits.shape[1]
    counts = routing_counts(offsets)
    if routing_mode != "sigmoid_noaux_tc":
        probabilities = logits.float().softmax(-1)
        # Counts and probability sums are additive over token chunks. Their
        # inner product must run once over the completed expert vectors.
        probability_sum = probabilities.sum(0)
        auxiliary = experts * torch.dot(
            counts.float() / ids.numel(), probability_sum / logits.shape[0]
        )
        return auxiliary, counts, probability_sum
    from .moe_common import routing_statistics

    rows = logits.shape[0]
    auxiliary, _counts, probability_sum = routing_statistics(
        logits,
        ids,
        routing_mode=routing_mode,
        lengths=(rows,) if lengths is None else tuple(int(n) for n in lengths),
        experts=experts,
    )
    return auxiliary, counts, probability_sum


def dispatch_rows(x, order, slots):
    return _dispatch(x, order, slots)


def combine_rows(y, order, slots, weights, residual=None):
    return _combine(y, order, slots, weights, residual)


@flop_formula(layout, _dispatch, routing_counts)
def _gather_flops(*args, out_val=None, **kwargs):
    return 0


@flop_formula(_dispatch_backward)
def _dispatch_backward_flops(grad, slots, out_val=None):
    return slots.shape[0] * (slots.shape[1] - 1) * grad.shape[1]


@flop_formula(sum_rows)
def _sum_rows_flops(y, order, slots, out_val=None):
    return _dispatch_backward_flops(y, slots)


@flop_formula(_combine)
def _combine_flops(y, order, slots, weights, residual, out_val=None):
    return 2 * y.numel()


@flop_formula(_combine_backward)
def _combine_backward_flops(grad, y, order, slots, weights, out_val=None):
    return 3 * y.numel()


@flop_formula(_router_logits)
def _router_logits_flops(hidden, weight, grad_dtype=None, out_val=None):
    del out_val
    return 2 * hidden.shape[0] * hidden.shape[1] * weight.shape[0]


@flop_formula(_router_logits_backward)
def _router_logits_backward_flops(
    grad, hidden, weight, need_hidden, need_weight, grad_dtype=None, out_val=None
):
    del grad, out_val
    # The weight's gradient takes two products (the cotangent's bf16 pieces).
    product = 2 * hidden.shape[0] * hidden.shape[1] * weight.shape[0]
    return product * (int(need_hidden) + 2 * int(need_weight))


@flop_formula(_route)
def _route_flops(logits, bias, top_k, mode, *_rest, out_val=None):
    del bias, out_val
    return (
        6
        * logits.shape[0]
        * (top_k if mode == "topk_then_softmax" else logits.shape[1])
    )


@flop_formula(_route_backward)
def _route_backward_flops(grad, weights, ids, logits, mode, out_val=None):
    return 4 * logits.numel()
