"""The logical work of every operation, independent of any implementation.

One estimator per semantic operation, taking the operation's own forward
arguments plus ``entrypoint`` and returning the ``CostHints`` the canonical
estimate is made of: logical FLOPs and minimum tensor traffic. Each is
registered here, so ``estimate_implementation`` has a canonical answer for
every operation, and every provider's custom operator derives its flop
formula from the same arithmetic instead of carrying its own.

Logical means the mathematical work, not what one kernel does: two per
multiply-add of a matrix product, a small constant per element of an
elementwise or normalizing pass, zero for a gather. Work whose extent depends
on values a shape cannot show is bounded from the shapes: packed attention
charges every sequence at ``max_seqlen``, a mixture of experts charges every
assignment as one row of dense expert work. Minimum traffic reads each input
once and writes each output once; what an implementation adds on top of that
is its own ``estimate`` to report.
"""

from __future__ import annotations

import torch

from .context import weight_gradient_dtype
from .costs import CostHints, register_operation_estimator

#: The chunk length the delta-rule kernels tile a sequence into.
LINEAR_ATTENTION_CHUNK = 64


def _bytes(*tensors) -> int:
    return sum(
        value.numel() * value.element_size()
        for value in tensors
        if isinstance(value, torch.Tensor)
    )


def _rows(value: torch.Tensor) -> int:
    return value.numel() // value.shape[-1]


def _entrypoint(entrypoint: str) -> bool:
    if entrypoint not in {"forward", "backward"}:
        raise ValueError("entrypoint must be 'forward' or 'backward'")
    return entrypoint == "forward"


def rms_norm(x, weight, eps=1e-5, *, entrypoint="forward", **_kwargs) -> CostHints:
    """Square, reduce, rsqrt, scale by rstd and by the weight."""
    del eps
    elements = x.numel()
    rows = _rows(x)
    activation = _bytes(x)
    weight_bytes = _bytes(weight)
    if _entrypoint(entrypoint):
        return CostHints(
            logical_flops=5 * elements + 3 * rows,
            logical_bytes_accessed=2 * activation + weight_bytes,
            notes=(
                (
                    "logical FLOPs count square, reduction, scale, rsqrt, "
                    "and two multiplies"
                ),
                "logical bytes are minimum tensor traffic and exclude saved residuals",
            ),
        )
    return CostHints(
        logical_flops=10 * elements + rows,
        logical_bytes_accessed=3 * activation + 2 * weight_bytes + 4 * rows,
        notes=(
            (
                "backward logical bytes include dy/x/weight/rstd reads "
                "and dx/dweight writes"
            ),
        ),
    )


def layer_norm(
    x, weight, bias=None, eps=1e-5, *, entrypoint="forward", **_kwargs
) -> CostHints:
    """Mean, variance, normalize, and the affine map."""
    del eps
    elements = x.numel()
    rows = _rows(x)
    activation = _bytes(x)
    affine = _bytes(weight, bias)
    if _entrypoint(entrypoint):
        return CostHints(
            logical_flops=8 * elements + 4 * rows,
            logical_bytes_accessed=2 * activation + affine + 8 * rows,
            notes=("mean and rstd are written once per row at fp32",),
        )
    grad_dtype = weight_gradient_dtype() or weight.dtype
    grad_bytes = (1 + int(bias is not None)) * weight.numel() * grad_dtype.itemsize
    return CostHints(
        logical_flops=12 * elements + 2 * rows,
        logical_bytes_accessed=3 * activation + _bytes(weight) + grad_bytes + 8 * rows,
        notes=(
            "backward reads dy, x, weight and statistics and writes dx and affine gradients",
        ),
    )


def l2_norm(x, eps=1e-6, *, entrypoint="forward", **_kwargs) -> CostHints:
    """Square, reduce, rsqrt, scale."""
    del eps
    elements = x.numel()
    rows = _rows(x)
    activation = _bytes(x)
    if _entrypoint(entrypoint):
        return CostHints(
            logical_flops=3 * elements + rows,
            logical_bytes_accessed=2 * activation + 4 * rows,
        )
    return CostHints(
        logical_flops=5 * elements,
        logical_bytes_accessed=3 * activation + 4 * rows,
        notes=("backward reads dy, the normalized output and rstd; writes dx",),
    )


def gated_rms_norm(
    x, gate, weight, eps=1e-5, *, activation="silu", entrypoint="forward", **_kwargs
) -> CostHints:
    """RMSNorm of ``x`` multiplied by the selected activation of ``gate``."""
    del eps
    elements = x.numel()
    rows = _rows(x)
    activation_bytes = _bytes(x)
    weight_bytes = _bytes(weight)
    if _entrypoint(entrypoint):
        return CostHints(
            logical_flops=(10 if activation == "silu" else 9) * elements + 3 * rows,
            logical_bytes_accessed=3 * activation_bytes + weight_bytes + 4 * rows,
            notes=("normalization, selected gate activation, and elementwise product",),
        )
    return CostHints(
        logical_flops=(18 if activation == "silu" else 15) * elements + rows,
        logical_bytes_accessed=5 * activation_bytes + 2 * weight_bytes + 4 * rows,
        notes=(
            "backward reads dy, x, gate, weight and rstd; writes dx, dgate, dweight",
        ),
    )


def swiglu(gate, up, *, limit=None, entrypoint="forward", **_kwargs) -> CostHints:
    """``silu(gate) * up``: sigmoid, two products."""
    elements = gate.numel()
    element = _bytes(gate) // max(elements, 1)
    if _entrypoint(entrypoint):
        return CostHints(
            logical_flops=5 * elements,
            logical_bytes_accessed=3 * elements * element,
            notes=("the sigmoid counts as three: exp, add, reciprocal",),
        )
    return CostHints(
        logical_flops=10 * elements,
        logical_bytes_accessed=5 * elements * element,
        notes=("backward reads dy, gate and up; writes dgate and dup",),
    )


def packed_swiglu(packed, *, limit=None, entrypoint="forward", **_kwargs) -> CostHints:
    """``swiglu`` over the two halves of one ``[rows, 2 * width]`` tensor."""
    elements = packed.numel() // 2
    element = packed.element_size()
    if _entrypoint(entrypoint):
        return CostHints(
            logical_flops=5 * elements,
            logical_bytes_accessed=3 * elements * element,
        )
    return CostHints(
        logical_flops=10 * elements,
        logical_bytes_accessed=5 * elements * element,
    )


def gelu(x, *, entrypoint="forward", **_kwargs) -> CostHints:
    """The tanh approximation: a cubic, a tanh, and the half-sum product."""
    elements = x.numel()
    activation = _bytes(x)
    if _entrypoint(entrypoint):
        return CostHints(
            logical_flops=8 * elements,
            logical_bytes_accessed=2 * activation,
            notes=("tanh counts as one operation",),
        )
    return CostHints(
        logical_flops=12 * elements,
        logical_bytes_accessed=3 * activation,
    )


def _rotary(x, positions, cosine, sine, rotated, *, entrypoint) -> CostHints:
    rows = positions.numel()
    width = cosine.shape[-1]
    table = 2 * rows * width * cosine.element_size()
    del sine
    if _entrypoint(entrypoint):
        return CostHints(
            logical_flops=3 * rotated,
            logical_bytes_accessed=2 * _bytes(x) + _bytes(positions) + table,
            notes=(
                "each rotated element costs two products and one sum",
                "table bytes count the rows the positions select, once",
            ),
        )
    return CostHints(
        logical_flops=3 * rotated,
        logical_bytes_accessed=2 * _bytes(x) + _bytes(positions) + table,
        notes=("the inverse rotation costs what the rotation cost",),
    )


def rope(
    x, positions, base, cosine, sine, *, entrypoint="forward", **_kwargs
) -> CostHints:
    """Rotate every channel of every head."""
    del base
    return _rotary(x, positions, cosine, sine, x.numel(), entrypoint=entrypoint)


def partial_rope(
    x, positions, base, rotary_dim, cosine, sine, *, entrypoint="forward", **_kwargs
) -> CostHints:
    """Rotate the first ``rotary_dim`` channels of every head; pass the rest."""
    del base
    rotated = _rows(x) * int(rotary_dim)
    return _rotary(x, positions, cosine, sine, rotated, entrypoint=entrypoint)


def flash_attention(
    q,
    k,
    v,
    cu_seqlens,
    max_seqlen,
    *,
    causal=True,
    entrypoint="forward",
    **_kwargs,
) -> CostHints:
    """Scores and their product with the values, per query head.

    The sequence boundaries are data, so every token is charged as if its
    sequence were ``max_seqlen`` long; packed sequences of equal length make
    that exact. A causal mask halves the pairs.
    """
    tokens, heads, width = q.shape
    pairs = tokens * int(max_seqlen)
    lse = heads * tokens * 4
    if _entrypoint(entrypoint):
        return CostHints(
            logical_flops=(2 if causal else 4) * heads * width * pairs,
            logical_bytes_accessed=_bytes(q, k, v, cu_seqlens) + _bytes(q) + lse,
            notes=("attention pairs are bounded by tokens times max_seqlen",),
        )
    return CostHints(
        logical_flops=(5 if causal else 10) * heads * width * pairs,
        logical_bytes_accessed=(
            _bytes(q, k, v, cu_seqlens) + 2 * _bytes(q) + lse + _bytes(q, k, v)
        ),
        notes=(
            "backward recomputes the scores and forms dv, dp, dq and dk",
            "backward reads dy, q, k, v, the output and lse; writes dq, dk, dv",
        ),
    )


def dsa_attention(
    q, k, v, indices, lengths, *, entrypoint="forward", **_kwargs
) -> CostHints:
    """Attention from each query to the keys its ``indices`` row selects."""
    del lengths
    tokens, heads, width = q.shape
    value_width = v.shape[-1]
    selected = indices.shape[-1]
    per_head = tokens * selected * (width + value_width)
    lse = heads * tokens * 4
    if _entrypoint(entrypoint):
        return CostHints(
            logical_flops=2 * heads * per_head,
            logical_bytes_accessed=_bytes(q, k, v, indices) + _bytes(v) + lse,
        )
    return CostHints(
        logical_flops=5 * heads * per_head,
        logical_bytes_accessed=(
            _bytes(q, k, v, indices) + 2 * _bytes(v) + lse + _bytes(q, k, v)
        ),
    )


def causal_conv_silu(
    x,
    weight,
    cumulative,
    chunk_indices=None,
    *,
    entrypoint="forward",
    weight_gradient=True,
    **_kwargs,
) -> CostHints:
    """A depthwise causal convolution of width ``weight.shape[-1]``, then SiLU."""
    del cumulative, chunk_indices
    return _causal_conv_silu_cost(
        x.numel(), _bytes(x), weight, entrypoint, weight_gradient
    )


def causal_conv_silu_qkv(
    q, k, v, weight, cumulative, chunk_indices=None, *,
    entrypoint="forward", weight_gradient=True, **_kwargs,
) -> CostHints:
    """The same convolution on three projections; packing adds no arithmetic."""
    del cumulative, chunk_indices
    return _causal_conv_silu_cost(
        sum(t.numel() for t in (q, k, v)), _bytes(q, k, v),
        weight, entrypoint, weight_gradient,
    )


def _causal_conv_silu_cost(elements, activation, weight, entrypoint, weight_gradient):
    taps = weight.shape[-1]
    weight_bytes = _bytes(weight)
    if _entrypoint(entrypoint):
        return CostHints(
            logical_flops=(2 * taps + 5) * elements,
            logical_bytes_accessed=2 * activation + weight_bytes,
            notes=("two per tap, then the SiLU's five",),
        )
    return CostHints(
        logical_flops=((4 if weight_gradient else 2) * taps + 6) * elements,
        logical_bytes_accessed=3 * activation
        + (2 if weight_gradient else 1) * weight_bytes,
    )


def linear_attention(
    q,
    k,
    v,
    beta,
    a,
    a_log,
    dt_bias,
    cumulative,
    chunk_indices,
    *,
    entrypoint="forward",
    **_kwargs,
) -> CostHints:
    """The chunked gated delta rule.

    Per token and value head: the state update and the read from the state,
    each a product of the key and value widths, plus the intra-chunk
    attention over ``LINEAR_ATTENTION_CHUNK`` tokens.
    """
    del cumulative, chunk_indices
    tokens = q.shape[0]
    key_width = q.shape[-1]
    value_heads, value_width = v.shape[-2], v.shape[-1]
    chunk = LINEAR_ATTENTION_CHUNK
    per_token = 4 * key_width * value_width + 2 * chunk * (key_width + value_width)
    work = tokens * value_heads * per_token
    gate = tokens * value_heads * 4
    matrix = tokens * value_heads * chunk * v.element_size()
    inputs = _bytes(q, k, v, beta, a, a_log, dt_bias)
    if _entrypoint(entrypoint):
        return CostHints(
            logical_flops=work + 8 * tokens * value_heads,
            logical_bytes_accessed=inputs + _bytes(v) + gate + matrix,
            notes=("the per-head gate and the chunk matrix are the saved residuals",),
        )
    return CostHints(
        logical_flops=5 * work // 2 + 8 * tokens * value_heads,
        logical_bytes_accessed=(
            inputs
            + _bytes(v)
            + gate
            + matrix
            + _bytes(q, k, v, beta, a)
            + 8 * a_log.numel()
        ),
    )


def _moe_geometry(h2, router_weight, w13_experts, w2_experts, top_k):
    rows = _rows(h2)
    return {
        "rows": rows,
        "width": h2.shape[-1],
        "experts": router_weight.shape[0],
        "assignments": rows * int(top_k),
        "packed": w13_experts.shape[1],
        "expert_width": w2_experts.shape[2],
    }


def _moe_prepare_flops(rows, width, experts, assignments, packed, *, forward):
    router = 2 * rows * width * experts + 3 * rows * experts
    up = 2 * assignments * width * packed
    if forward:
        return router + up
    return 2 * router - 3 * rows * experts + 2 * up


def _moe_finish_flops(assignments, expert_width, width, *, forward):
    activation = 5 * assignments * expert_width
    down = 2 * assignments * expert_width * width
    combine = 2 * assignments * width
    if forward:
        return activation + down + combine
    return 2 * activation + 2 * down + combine


def moe_prepare(
    h2,
    router_weight,
    w13_experts,
    *,
    top_k,
    entrypoint="forward",
    fused_activation=False,
) -> CostHints:
    """The routing and up-projection region of ``moe``: logits, top-k, w13."""
    geometry = _moe_geometry(h2, router_weight, w13_experts, w13_experts, top_k)
    flops = _moe_prepare_flops(
        geometry["rows"],
        geometry["width"],
        geometry["experts"],
        geometry["assignments"],
        geometry["packed"],
        forward=_entrypoint(entrypoint),
    )
    if fused_activation:
        flops += 5 * geometry["assignments"] * (geometry["packed"] // 2)
    return CostHints(logical_flops=flops)


def moe_finish(
    h13, w2_experts, *, entrypoint="forward", activation_precomputed=False
) -> CostHints:
    """The activation, down-projection and combine region of ``moe``."""
    flops = _moe_finish_flops(
        h13.shape[0],
        w2_experts.shape[2],
        w2_experts.shape[1],
        forward=_entrypoint(entrypoint),
    )
    if activation_precomputed:
        flops -= 5 * h13.shape[0] * w2_experts.shape[2]
    return CostHints(logical_flops=flops)


def moe(
    h2,
    residual,
    router_weight,
    w13_experts,
    w2_experts,
    *,
    top_k,
    entrypoint="forward",
    **_kwargs,
) -> CostHints:
    """Router, dense expert work for every assignment, and the combine.

    Every one of the ``rows * top_k`` assignments is charged as one row of
    each expert matrix product, which is exact whatever the routing.
    """
    geometry = _moe_geometry(h2, router_weight, w13_experts, w2_experts, top_k)
    forward = _entrypoint(entrypoint)
    flops = _moe_prepare_flops(
        geometry["rows"],
        geometry["width"],
        geometry["experts"],
        geometry["assignments"],
        geometry["packed"],
        forward=forward,
    ) + _moe_finish_flops(
        geometry["assignments"],
        geometry["expert_width"],
        geometry["width"],
        forward=forward,
    )
    weights = _bytes(router_weight, w13_experts, w2_experts)
    h13 = geometry["assignments"] * geometry["packed"] * h2.element_size()
    if forward:
        return CostHints(
            logical_flops=flops,
            logical_bytes_accessed=_bytes(h2, residual) + weights + _bytes(h2),
            notes=(
                (
                    "minimum traffic reads the activations and every expert once and "
                    "writes the output; dispatch and h13 traffic is the implementation's"
                ),
            ),
        )
    return CostHints(
        logical_flops=flops,
        logical_bytes_accessed=4 * _bytes(h2) + 2 * weights + h13,
        notes=("backward reads dy, h2, the weights and h13; writes every gradient",),
    )


def expert_projection_flops(assignments, in_features, out_features):
    """Every assigned row multiplies one expert matrix, counting two per MAC."""
    return 2 * assignments * in_features * out_features


def microscaled_expert_linear(
    x,
    payload,
    scales,
    offsets,
    amax=None,
    denominator=None,
    order=None,
    slots=None,
    keep_rows=False,
    adapter=None,
    *,
    entrypoint="forward",
    **_kwargs,
) -> CostHints:
    """Packed frozen bank and optional adapter A, before expert combination."""
    routed = order is not None
    rows = order.numel() if routed else x.shape[0]
    width, outputs = x.shape[1], payload.shape[1]
    rank = 0 if adapter is None else adapter.shape[1]
    base = expert_projection_flops(rows, width, outputs)
    low = expert_projection_flops(rows, width, rank)
    row_bytes = rows * x.element_size()
    bank = _bytes(payload, scales, amax, denominator)
    notes = (
        (
            "Counts the packed bank at its stored dtype and all expert assignments. "
            "Quantization, sorting, and provider scratch are implementation costs."
        ),
    )
    if _entrypoint(entrypoint):
        extra = rank if adapter is not None else (width if routed and keep_rows else 0)
        return CostHints(
            logical_flops=base + low,
            logical_bytes_accessed=bank
            + _bytes(x, offsets, order, slots, adapter)
            + row_bytes * (outputs + extra),
            notes=notes,
        )
    # Price the VJP for differentiable inputs, with cotangents for each output.
    need_x = x.requires_grad
    need_a = adapter is not None and adapter.requires_grad
    if not (need_x or need_a):
        return CostHints(logical_flops=0, logical_bytes_accessed=0, notes=notes)
    flops = 0
    moved = _bytes(offsets)
    if need_x:
        flops = base + low
        moved += bank + _bytes(adapter, slots, x) + row_bytes * outputs
        if routed:
            flops += (rows - x.shape[0]) * width  # sum the top-k row gradients
        if rank or keep_rows:
            flops += rows * width  # combine base and auxiliary cotangents
        if keep_rows:
            moved += row_bytes * width
    if rank:
        moved += row_bytes * rank  # low-rank output cotangent, read once
    if need_a:
        flops += low
        dtype = weight_gradient_dtype() or adapter.dtype
        moved += _bytes(x, order) + adapter.numel() * dtype.itemsize
    return CostHints(logical_flops=flops, logical_bytes_accessed=moved, notes=notes)


def cross_entropy(
    logits,
    targets,
    weight=None,
    ignore_index=-100,
    reduction="mean",
    *,
    entrypoint="forward",
    **_kwargs,
) -> CostHints:
    """Row-wise log-sum-exp and the gathered target term."""
    del ignore_index, reduction
    rows, vocabulary = logits.shape
    elements = logits.numel()
    logits_bytes = _bytes(logits)
    targets_bytes = _bytes(targets)
    weight_bytes = _bytes(weight)
    if _entrypoint(entrypoint):
        return CostHints(
            logical_flops=4 * elements + 2 * rows,
            logical_bytes_accessed=(
                logits_bytes + targets_bytes + weight_bytes + 4 * rows
            ),
            notes=(
                f"logical estimate assumes {rows} rows and vocabulary {vocabulary}",
                "comparisons and max reductions are excluded from the FLOP count",
            ),
        )
    return CostHints(
        logical_flops=4 * elements,
        logical_bytes_accessed=(
            2 * logits_bytes + targets_bytes + weight_bytes + 8 * rows
        ),
        notes=("backward bytes include logits, per-row cotangent/LSE, and logits VJP",),
    )


def head_loss(
    hidden,
    head_weight,
    targets,
    *,
    chunk_size=None,
    valid_rows=None,
    weight_grad_dtype=None,
    need_hidden_grad=True,
    need_head_grad=True,
    entrypoint="forward",
    **_kwargs,
) -> CostHints:
    """Logits, their cross entropy, and both seed-one gradients, in the forward.

    The backward only scales the two gradients the forward already made.
    """
    del chunk_size, valid_rows
    rows = _rows(hidden)
    width = hidden.shape[-1]
    vocabulary = head_weight.shape[0]
    grad_dtype = weight_grad_dtype or weight_gradient_dtype() or head_weight.dtype
    gradients = int(need_hidden_grad) * _bytes(hidden) + (
        int(need_head_grad) * head_weight.numel() * grad_dtype.itemsize
    )
    if _entrypoint(entrypoint):
        return CostHints(
            logical_flops=2
            * rows
            * width
            * vocabulary
            * (1 + int(need_hidden_grad) + int(need_head_grad))
            + 6 * rows * vocabulary,
            logical_bytes_accessed=(
                _bytes(hidden, head_weight, targets) + gradients + 4
            ),
            notes=(
                "logits and only requested hidden/head gradient products",
                "the logits are never written whole; the chunking is the implementation's",
            ),
        )
    return CostHints(
        logical_flops=(
            int(need_hidden_grad) * rows * width
            + int(need_head_grad) * vocabulary * width
        ),
        logical_bytes_accessed=2 * gradients
        + (4 if need_hidden_grad or need_head_grad else 0),
        notes=("backward scales the two seed-one gradients by the loss cotangent",),
    )


def lora_head_loss(
    hidden,
    head_weight,
    lora_a,
    lora_b,
    targets,
    *,
    need_hidden_grad=True,
    need_head_grad=False,
    need_lora_a_grad=True,
    need_lora_b_grad=True,
    weight_grad_dtype=None,
    entrypoint="forward",
    **_kwargs,
) -> CostHints:
    """Chunked base/low-rank projection and requested first-order seeds."""
    rows, width, vocab, rank = (
        _rows(hidden),
        hidden.shape[-1],
        head_weight.shape[0],
        lora_a.shape[0],
    )
    needs = (need_hidden_grad, need_head_grad, need_lora_a_grad, need_lora_b_grad)
    tensors = (hidden, head_weight, lora_a, lora_b)
    seed_elements = sum(
        t.numel() for t, needed in zip(tensors, needs, strict=True) if needed
    )
    seed_bytes = sum(
        t.numel()
        * (
            t.element_size()
            if i == 0 or weight_grad_dtype is None
            else torch.empty((), dtype=weight_grad_dtype).element_size()
        )
        for i, (t, needed) in enumerate(zip(tensors, needs, strict=True))
        if needed
    )
    if not _entrypoint(entrypoint):
        return CostHints(
            logical_flops=seed_elements,
            logical_bytes_accessed=2 * seed_bytes + 4,
            notes=("scale only requested seed-one VJPs by the scalar cotangent",),
        )
    base = 2 * rows * width * vocab
    input_factor = 2 * rows * width * rank
    output_factor = 2 * rows * vocab * rank
    flops = base + input_factor + output_factor + 8 * rows * vocab
    flops += int(need_hidden_grad) * (base + input_factor + rows * width)
    flops += int(need_head_grad) * base
    flops += int(need_lora_a_grad) * input_factor
    flops += int(need_lora_b_grad) * (output_factor + vocab * rank)
    flops += int(need_hidden_grad or need_lora_a_grad) * (output_factor + rows * rank)
    return CostHints(
        logical_flops=flops,
        logical_bytes_accessed=_bytes(*tensors, targets) + seed_bytes + 4,
        notes=(
            "base projection plus two low-rank products; logits consumed in chunks",
            "frozen base weights have no dense gradient product or seed storage",
        ),
    )


def head_objective(
    hidden,
    head_weight,
    targets,
    *,
    lora_a=None,
    lora_b=None,
    inputs=(),
    controls=(),
    logit_softcap=None,
    need_hidden_grad=None,
    need_head_grad=None,
    need_lora_a_grad=None,
    need_lora_b_grad=None,
    weight_grad_dtype=None,
    entrypoint="forward",
    **_kwargs,
) -> CostHints:
    """Chunked projection, log-probabilities and requested seed-one VJPs."""
    tensors = (hidden, head_weight, lora_a, lora_b)
    flags = (need_hidden_grad, need_head_grad, need_lora_a_grad, need_lora_b_grad)
    grad_enabled = entrypoint == "backward" or torch.is_grad_enabled()
    needs = tuple(
        t is not None and (grad_enabled and t.requires_grad if flag is None else flag)
        for t, flag in zip(tensors, flags, strict=True)
    )
    dx, dw, da, db = needs
    seed_elements = seed_bytes = 0
    for i, (t, needed) in enumerate(zip(tensors, needs, strict=True)):
        if needed:
            dtype = (
                t.dtype
                if i == 0
                else (weight_grad_dtype or weight_gradient_dtype() or t.dtype)
            )
            seed_elements += t.numel()
            seed_bytes += t.numel() * dtype.itemsize
    if not _entrypoint(entrypoint):
        return CostHints(
            logical_flops=seed_elements,
            logical_bytes_accessed=2 * seed_bytes + (4 if any(needs) else 0),
        )
    rows, width, vocab = targets.numel(), hidden.shape[-1], head_weight.shape[0]
    logits = rows * vocab
    base = 2 * logits * width
    # Logsumexp plus the selected target, with optional softmax VJP. A cap
    # costs div/tanh/mul forward and square/subtract/mul for its derivative.
    per_logit = 4 + 3 * int(logit_softcap is not None)
    flops = (
        base * (1 + int(dx) + int(dw))
        + per_logit * logits * (1 + int(any(needs)))
        + 2 * rows
    )
    if lora_a is not None:
        rank = lora_a.shape[0]
        input_factor = 2 * rows * width * rank
        output_factor = 2 * logits * rank
        flops += input_factor * (1 + int(dx) + int(da))
        flops += output_factor * (1 + int(dx or da) + int(db))
        flops += 2 * logits + int(dx or da or db) * logits + int(dx) * rows * width
    return CostHints(
        logical_flops=flops,
        logical_bytes_accessed=_bytes(*tensors, targets, *inputs, *controls)
        + seed_bytes
        + 4 * (1 + rows),
        notes=(
            (
                "Includes FP32 loss and per-row log-probabilities. Excludes the "
                "installed row objective's scalar arithmetic and chunk-local workspace."
            ),
        ),
    )


def embedding(tokens, weight, *, entrypoint="forward", **_kwargs) -> CostHints:
    """A gather of ``weight`` rows; the backward scatters the rows' gradients."""
    rows = tokens.numel()
    width = weight.shape[-1]
    gathered = rows * width * weight.element_size()
    if _entrypoint(entrypoint):
        return CostHints(
            logical_flops=0,
            logical_bytes_accessed=_bytes(tokens) + 2 * gathered,
            notes=("a gather does no arithmetic",),
        )
    return CostHints(
        logical_flops=rows * width,
        logical_bytes_accessed=_bytes(tokens) + gathered + _bytes(weight),
        notes=("backward adds each row's gradient into the table's gradient",),
    )


def adamw(
    parameter, gradient, exp_avg, exp_avg_sq, step, *, entrypoint="forward", **_kwargs
) -> CostHints:
    """One AdamW update: decay, both moments, bias corrections, the step."""
    if not _entrypoint(entrypoint):
        return CostHints(notes=("optimizer update has no differentiable VJP",))
    return CostHints(
        logical_flops=20 * parameter.numel(),
        logical_bytes_accessed=(
            _bytes(parameter, gradient, exp_avg, exp_avg_sq)
            + _bytes(parameter, exp_avg, exp_avg_sq)
            + 2 * step.element_size()
        ),
        notes=("twenty per element: decay, two moments, two corrections, the update",),
    )


def mhc_post_flops(streams, *, backward=False):
    """Mixing plus expanded branch addition; backward computes all four VJPs."""
    return (4 if backward else 2) * (streams.shape[-2] + 1) * streams.numel()


def mhc_sinkhorn_flops(logits, iterations, *, backward=False, recompute=False):
    """Scalar-operation estimate; each transcendental counts as one operation."""
    passes = 2 * iterations - 1
    forward = logits.numel() * (4 + 3 * passes)
    if not backward:
        return forward
    return logits.numel() * (5 + 7 * passes) + (forward if recompute else 0)


def mhc_combine(branch, streams, post, mixing, *, entrypoint="forward", **_kwargs):
    forward = _entrypoint(entrypoint)
    inputs = _bytes(branch, streams, post, mixing)
    return CostHints(
        logical_flops=mhc_post_flops(streams, backward=not forward),
        logical_bytes_accessed=inputs * (1 if forward else 2) + _bytes(streams),
        notes=(
            "all four input gradients counted; minimum tensor traffic excludes provider scratch",
        ),
    )


def mhc_pre(
    streams, projection, bias, scale, *, iterations=20, entrypoint="forward", **_kwargs
):
    n, d = streams.shape[-2:]
    tokens = streams.numel() // (n * d)
    coefficients = n * (n + 2)
    projection_flops = 2 * tokens * n * d * coefficients
    sinkhorn_passes = 2 * iterations - 1
    if _entrypoint(entrypoint):
        flops = (
            projection_flops
            + 6 * streams.numel()
            + 3 * tokens
            + tokens * (14 * n + n * n * (6 + 3 * sinkhorn_passes))
        )
        output_bytes = tokens * ((n + n * n) * 4 + d * streams.element_size())
        traffic = _bytes(streams, projection, bias, scale) + output_bytes
    else:
        flops = (
            2 * projection_flops
            + 14 * streams.numel()
            + tokens * (24 * n + n * n * (11 + 7 * sinkhorn_passes))
        )
        output_bytes = tokens * ((n + n * n) * 4 + d * streams.element_size())
        traffic = 2 * _bytes(streams, projection, bias, scale) + output_bytes
    return CostHints(
        logical_flops=flops,
        logical_bytes_accessed=traffic,
        notes=(
            "scalar-operation estimate; counts all parameter gradients and no recomputation",
        ),
    )


for _name, _estimator in (
    ("mhc_pre", mhc_pre),
    ("mhc_combine", mhc_combine),
    ("rms_norm", rms_norm),
    ("layer_norm", layer_norm),
    ("l2_norm", l2_norm),
    ("gated_rms_norm", gated_rms_norm),
    ("swiglu", swiglu),
    ("packed_swiglu", packed_swiglu),
    ("gelu", gelu),
    ("rope", rope),
    ("partial_rope", partial_rope),
    ("flash_attention", flash_attention),
    ("dsa_attention", dsa_attention),
    ("causal_conv_silu", causal_conv_silu),
    ("causal_conv_silu_qkv", causal_conv_silu_qkv),
    ("linear_attention", linear_attention),
    ("moe", moe),
    ("microscaled_expert_linear", microscaled_expert_linear),
    ("cross_entropy", cross_entropy),
    ("head_loss", head_loss),
    ("head_objective", head_objective),
    ("lora_head_loss", lora_head_loss),
    ("embedding", embedding),
    ("adamw", adamw),
):
    register_operation_estimator(_name, _estimator)


__all__ = [
    "LINEAR_ATTENTION_CHUNK",
    "adamw",
    "causal_conv_silu",
    "causal_conv_silu_qkv",
    "cross_entropy",
    "dsa_attention",
    "embedding",
    "flash_attention",
    "gated_rms_norm",
    "gelu",
    "head_loss",
    "head_objective",
    "l2_norm",
    "layer_norm",
    "linear_attention",
    "lora_head_loss",
    "mhc_combine",
    "mhc_post_flops",
    "mhc_pre",
    "mhc_sinkhorn_flops",
    "microscaled_expert_linear",
    "moe",
    "moe_finish",
    "moe_prepare",
    "packed_swiglu",
    "partial_rope",
    "rms_norm",
    "rope",
    "swiglu",
]
