"""Per-token attention over RMS-normalized residual blocks."""

import torch

from .dispatch.costs import flop_formula
from .rms_norm import _normalized_fp32


def _weights(states, queries, eps):
    values, inverse_rms = _normalized_fp32(states, eps)
    query = queries.reshape(-1, states.shape[-1])
    expanded = query.expand(*values.shape[:-2], *query.shape)
    probs = ((expanded @ values.transpose(-1, -2)) * states.shape[-1] ** -0.5).softmax(
        -1
    )
    return values, query, probs, inverse_rms


@torch.library.custom_op("mlops::attention_residual", mutates_args=())
def attention_residual(
    states: torch.Tensor, queries: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Mix BF16 or FP32 residual states in FP32 and store the result in the state dtype."""
    if (
        states.dtype not in (torch.bfloat16, torch.float32)
        or queries.dtype != torch.float32
    ):
        raise ValueError(
            "attention residuals require BF16 or FP32 states and FP32 queries"
        )
    if states.is_cuda:
        from .kernels import attention_residual as kernel

        if kernel.supports(states, queries):
            return kernel.forward(states, queries, eps)
    with torch.autocast(device_type=states.device.type, enabled=False):
        values, _, probs, _ = _weights(states, queries, eps)
        return (probs @ values).to(states.dtype)


@attention_residual.register_fake
def _fake(states, queries, eps=1e-6):
    width = states.shape[-1]
    return states.new_empty((*states.shape[:-2], queries.numel() // width, width))


def _context(ctx, inputs, output):
    states, queries, ctx.eps = inputs
    ctx.save_for_backward(states, queries)


@torch.library.custom_op(
    "mlops::attention_residual_backward",
    mutates_args=(),
    schema="(Tensor grad, Tensor states, Tensor queries, float eps, bool need_states, bool need_queries) -> (Tensor?, Tensor?)",
)
def _vjp(
    grad: torch.Tensor,
    states: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
    need_states: bool,
    need_queries: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if states.is_cuda:
        from .kernels import attention_residual as kernel

        if kernel.supports(states, queries):
            return kernel.backward(
                grad, states, queries, eps, need_states, need_queries
            )
    with torch.autocast(device_type=states.device.type, enabled=False):
        return _torch_vjp(grad, states, queries, eps, need_states, need_queries)


def _torch_vjp(grad, states, queries, eps, need_states, need_queries):
    values, query, probs, inv = _weights(states, queries, eps)
    grad = grad.float()
    dp = grad @ values.transpose(-1, -2)
    scores = probs * (dp - (dp * probs).sum(-1, keepdim=True))
    scores = scores * states.shape[-1] ** -0.5
    ds = dq = None
    if need_states:
        dv = probs.transpose(-1, -2) @ grad + scores.transpose(-1, -2) @ query
        ds = ((dv - values * (dv * values).mean(-1, keepdim=True)) * inv).to(
            states.dtype
        )
    if need_queries:
        dq = (scores @ values).sum_to_size(query.shape).reshape_as(queries)
    return ds, dq


@_vjp.register_fake
def _fake_vjp(grad, states, queries, eps, need_states, need_queries):
    return (
        states.new_empty(states.shape) if need_states else None,
        queries.new_empty(queries.shape) if need_queries else None,
    )


def _backward(ctx, grad):
    return (*_vjp(grad, *ctx.saved_tensors, ctx.eps, *ctx.needs_input_grad[:2]), None)


attention_residual.register_autograd(_backward, setup_context=_context)


@flop_formula(attention_residual)
def _flops(states, queries, eps=1e-6, *, out_val=None):
    rows = states.shape[:-1].numel()
    queries_per_token = queries.numel() // states.shape[-1]
    # RMS normalization, two matrix products, scaled scores and softmax.
    return 3 * (states.numel() + rows) + queries_per_token * (
        4 * states.numel() + 5 * rows
    )


@flop_formula(_vjp)
def _vjp_flops(grad, states, queries, eps, need_states, need_queries, out_val=None):
    if not (need_states or need_queries):
        return 0
    rows = states.shape[:-1].numel()
    queries_per_token = queries.numel() // states.shape[-1]
    product = 2 * states.numel() * queries_per_token
    # Rebuild normalized states and probabilities. The product for dP costs
    # as much as the forward mix. Then differentiate softmax and the scale.
    flops = _flops(states, queries) + 5 * rows * queries_per_token
    if need_states:
        flops += 2 * product + 6 * states.numel() + rows
    if need_queries:
        tokens = states.shape[:-2].numel()
        flops += product + max(tokens - 1, 0) * queries.numel()
    return flops
