"""Per-token attention over RMS-normalized residual blocks."""

import torch

from ...dispatch.costs import flop_formula
from .rms_transforms import _normalized_fp32


def _output_shape(states, queries):
    if isinstance(states, torch.Tensor):
        if states.ndim < 2 or states.shape[-2] == 0:
            raise ValueError("expected a residual stream axis before the feature axis")
        x, prefix = states, states.shape[:-2]
    else:
        if not states or states[0].ndim < 1:
            raise ValueError(
                "expected at least one residual stream with a feature axis"
            )
        x = states[0]
        if any(
            v.shape != x.shape or v.dtype != x.dtype or v.device != x.device
            for v in states[1:]
        ):
            raise ValueError("residual streams must share shape, device and dtype")
        prefix = x.shape[:-1]
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("attention residuals require BF16 or FP32 states")
    if (
        queries.ndim not in (1, 2)
        or queries.shape[-1] != x.shape[-1]
        or not queries.numel()
        or queries.device != x.device
        or queries.dtype != torch.float32
    ):
        raise ValueError(
            "expected colocated FP32 queries with the residual feature width"
        )
    return (*prefix, queries.numel() // x.shape[-1], x.shape[-1])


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
    _output_shape(states, queries)
    if states.is_cuda:
        from ...kernels import attention_residual as kernel

        if kernel.supports(states, queries):
            return kernel.forward(states, queries, eps)
    with torch.autocast(device_type=states.device.type, enabled=False):
        values, _, probs, _ = _weights(states, queries, eps)
        return (probs @ values).to(states.dtype)


@attention_residual.register_fake
def _fake(states, queries, eps=1e-6):
    return states.new_empty(_output_shape(states, queries))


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
        from ...kernels import attention_residual as kernel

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


def _stream_weights(states, queries, eps):
    normalized = [_normalized_fp32(x, eps) for x in states]
    query = queries.reshape(-1, states[0].shape[-1])
    scores = torch.stack([value @ query.T for value, _ in normalized], dim=-1)
    return normalized, query, (scores * query.shape[1] ** -0.5).softmax(-1)


@torch.library.custom_op("mlops::attention_residual_streams", mutates_args=())
def attention_residual_streams(
    states: list[torch.Tensor], queries: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Mix separate residual tensors directly, preserving their storage dtype."""
    shape = _output_shape(states, queries)
    x = states[0]
    if x.is_cuda:
        from ...kernels import attention_residual as kernel

        if kernel.supports(tuple(states), queries):
            return kernel.forward(tuple(states), queries, eps)
    with torch.autocast(device_type=x.device.type, enabled=False):
        normalized, _, probs = _stream_weights(states, queries, eps)
        out = x.new_zeros(shape, dtype=torch.float32)
        for i, (value, _) in enumerate(normalized):
            out.addcmul_(probs[..., i, None], value.unsqueeze(-2))
        return out.to(x.dtype)


@attention_residual_streams.register_fake
def _streams_fake(states, queries, eps=1e-6):
    shape = _output_shape(states, queries)
    return states[0].new_empty(shape)


@torch.library.custom_op(
    "mlops::attention_residual_streams_backward",
    mutates_args=(),
    schema="(Tensor grad, Tensor[] states, Tensor queries, float eps, bool[] need_states, bool need_queries) -> (Tensor[], Tensor?)",
)
def _streams_vjp(grad, states, queries, eps, need_states, need_queries):
    if not (any(need_states) or need_queries):
        return [], None
    if states[0].is_cuda:
        from ...kernels import attention_residual as kernel

        if kernel.supports(tuple(states), queries):
            return kernel.backward(
                grad, tuple(states), queries, eps, need_states, need_queries
            )
    with torch.autocast(device_type=states[0].device.type, enabled=False):
        normalized, query, probs = _stream_weights(states, queries, eps)
        g = grad.float()
        dp = torch.stack([(g * v.unsqueeze(-2)).sum(-1) for v, _ in normalized], -1)
        scores = (
            probs * (dp - (dp * probs).sum(-1, keepdim=True)) * query.shape[1] ** -0.5
        )
        dx = []
        dq = query.new_zeros(query.shape) if need_queries else None
        for i, (v, inv) in enumerate(normalized):
            ds = scores[..., i]
            if need_states[i]:
                dv = (probs[..., i, None] * g).sum(-2) + ds @ query
                dx.append(
                    ((dv - v * (dv * v).mean(-1, keepdim=True)) * inv).to(
                        states[i].dtype
                    )
                )
            if need_queries:
                dq.add_(
                    ds.reshape(-1, query.shape[0]).T @ v.reshape(-1, query.shape[1])
                )
        return dx, dq.reshape_as(queries) if need_queries else None


@_streams_vjp.register_fake
def _streams_vjp_fake(grad, states, queries, eps, need_states, need_queries):
    return (
        [
            torch.empty_like(x, memory_format=torch.contiguous_format)
            for x, need in zip(states, need_states, strict=True)
            if need
        ],
        torch.empty_like(queries, memory_format=torch.contiguous_format)
        if need_queries
        else None,
    )


def _streams_context(ctx, inputs, output):
    states, queries, ctx.eps = inputs
    ctx.save_for_backward(*states, queries)


def _streams_backward(ctx, grad):
    *states, queries = ctx.saved_tensors
    needs, need_query = ctx.needs_input_grad[:2]
    dx, dq = _streams_vjp(grad, states, queries, ctx.eps, needs, need_query)
    gradients = iter(dx)
    state_grads = [next(gradients) if need else None for need in needs]
    return (
        (state_grads, dq, None) if len(ctx.needs_input_grad) == 3 else (state_grads, dq)
    )


attention_residual_streams.register_autograd(
    _streams_backward, setup_context=_streams_context
)


def _mix_flops(elements, rows, nq):
    return 3 * (elements + rows) + nq * (4 * elements + 5 * rows)


def _gradient_flops(tokens, blocks, width, nq, live_blocks, need_queries):
    if not (live_blocks or need_queries):
        return 0
    rows = tokens * blocks
    elements = rows * width
    flops = _mix_flops(elements, rows, nq) + 5 * rows * nq
    flops += tokens * live_blocks * (width * (4 * nq + 6) + 1)
    if need_queries:
        flops += 2 * elements * nq + max(tokens - 1, 0) * nq * width
    return flops


@flop_formula(attention_residual)
def _flops(states, queries, eps=1e-6, *, out_val=None):
    return _mix_flops(
        states.numel(), states.shape[:-1].numel(), queries.numel() // states.shape[-1]
    )


@flop_formula(_vjp)
def _vjp_flops(grad, states, queries, eps, need_states, need_queries, out_val=None):
    blocks, width = states.shape[-2:]
    return _gradient_flops(
        states.shape[:-2].numel(),
        blocks,
        width,
        queries.numel() // width,
        blocks if need_states else 0,
        need_queries,
    )


@flop_formula(attention_residual_streams)
def _streams_flops(states, queries, eps=1e-6, *, out_val=None):
    x = states[0]
    return _mix_flops(
        x.numel() * len(states),
        x.shape[:-1].numel() * len(states),
        queries.numel() // x.shape[-1],
    )


@flop_formula(_streams_vjp)
def _streams_vjp_flops(
    grad, states, queries, eps, need_states, need_queries, out_val=None
):
    x = states[0]
    return _gradient_flops(
        x.shape[:-1].numel(),
        len(states),
        x.shape[-1],
        queries.numel() // x.shape[-1],
        sum(need_states),
        need_queries,
    )
