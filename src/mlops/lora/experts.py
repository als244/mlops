"""Routed expert adapters with independent or shared hidden-side factors."""

import torch
from torch import nn

from ..block_fp8 import BlockFP8Weight
from ..providers.expert_weights import (
    builtin_compute_support,
    dequantize_expert_weights,
    has_block_experts,
)
from ..swiglu import swiglu
from . import shared_outer
from .block_projection import block_projection
from .grouped import grouped_linear
from .routing import (
    combine_rows,
    dispatch_rows,
    layout,
    routing,
    routing_logits,
    statistics,
)


def factor_shapes(gate_up, down, rank, layout):
    """Canonical factor order. Shared gate and up A occupy separate rank slices."""
    experts, packed, width = gate_up
    if packed % 2 or tuple(down) != (experts, width, packed // 2) or rank <= 0:
        raise ValueError(
            "expected [E, 2H, D] and [E, D, H] expert weights and a positive rank"
        )
    if layout == "per_expert":
        outer, rows = experts, rank
    elif layout == "shared_outer":
        outer, rows = 1, 2 * rank
    else:
        raise ValueError("factor layout must be per_expert or shared_outer")
    return (
        (outer, rows, width),
        (experts, packed, rank),
        (experts, rank, down[2]),
        (outer, down[1], rank),
    )


def initialize_factors(module, gate_up, down, config):
    """Register only small factors, preserving the existing base parameters.

    Base weights use ``[E, out, in]``. Each shared factor keeps a singleton
    expert axis. The two shared gate/up input projections stack along rank.
    """
    if config.routed_experts == "none":
        return
    options = {"device": gate_up.device, "dtype": config.factor_dtype}
    shapes = factor_shapes(
        gate_up.shape, down.shape, config.rank, config.routed_experts
    )
    for name, shape in zip(
        ("gate_up_a", "gate_up_b", "down_a", "down_b"), shapes, strict=True
    ):
        module.register_parameter(
            "lora_" + name, nn.Parameter(torch.empty(shape, **options))
        )
    reset_factors(module)


def reset_factors(module):
    for prefix in ("gate_up", "down"):
        a, b = getattr(module, f"lora_{prefix}_a"), getattr(module, f"lora_{prefix}_b")
        nn.init.normal_(a, std=a.shape[2] ** -0.5)
        nn.init.zeros_(b)


def _project(x, weight, factors, offsets, scale, precision):
    base = (
        block_projection(x, weight, offsets, precision)
        if isinstance(weight, BlockFP8Weight)
        else grouped_linear(x, weight, offsets)
    )
    if factors is None:
        return base
    a, b = factors
    low = grouped_linear(x, a.to(x.dtype), offsets)
    adapter = grouped_linear(low, b.to(x.dtype), offsets)
    if isinstance(scale, (int, float)) and scale == 1:
        return base + adapter
    return base + scale * adapter


def expert_lora(
    hidden,
    residual,
    router_weight,
    gate_up,
    down,
    a13,
    b13,
    a2,
    b2,
    *,
    top_k,
    routing_mode,
    scale,
    router_bias=None,
    n_group=1,
    topk_group=1,
    routed_scaling=1.0,
    lengths=None,
    swiglu_limit=None,
    implementation="auto",
    compute_precision=None,
):
    """Fused kernels with compiler-visible low-rank projections and lifetimes.

    Weight shapes are [E,2H,D] and [E,D,H] with factors [E,R,D], [E,2H,R],
    [E,R,H], [E,D,R]. Shared-outer uses [1,2R,D], [E,2H,R], [E,R,H],
    [1,D,R] with separate gate and up A projections. router_weight is
    [E,D]. No dense B@A update or frozen
    base weight gradient is constructed.

    Routing and its statistics are `mlops.moe`'s: ``routing_mode`` a softmax
    mode, or ``"sigmoid_noaux_tc"`` with the correction ``router_bias``
    (selection only), ``n_group``/``topk_group`` and ``routed_scaling``, its
    balance statistic taken per sequence of ``lengths``. ``swiglu_limit``
    clamps every expert's SwiGLU as `mlops.moe`'s does.

    ``implementation`` is ``"auto"`` (SonicMoE's kernels where they apply --
    compute capability 9.x/10.x, bfloat16, the ``quack`` and ``sonicmoe``
    extras -- else the builtin grouped GEMMs), ``"builtin"``, or
    ``"sonicmoe"``, which fails with the reason where it does not apply.
    ``compute_precision`` is `mlops.moe`'s: ``None`` for the base weights'
    own precision (FP8 for ``QuackFP8Weight`` or ``BlockFP8Weight``
    containers, which a frozen base loaded from an FP8 checkpoint is),
    ``"bf16"``, ``"fp8_current"`` or ``"fp8_block"``; the builtin composition
    uses native block-scaled FP8 on supported GPUs and BF16 tiles on older GPUs.
    With block-scaled banks, ``"auto_block_128"`` selects the same per-row,
    128-feature activation scaling as `mlops.moe`, including input gradients.
    """
    layout_name = "shared_outer" if a13.shape[1] != b13.shape[2] else "per_expert"
    expected = factor_shapes(gate_up.shape, down.shape, b13.shape[2], layout_name)
    if tuple(t.shape for t in (a13, b13, a2, b2)) != expected:
        raise ValueError(
            f"invalid {layout_name} expert LoRA factors, expected {expected}"
        )
    if implementation not in ("auto", "builtin", "sonicmoe"):
        raise ValueError(f"unknown expert LoRA implementation {implementation!r}")
    if swiglu_limit is not None:
        swiglu_limit = float(swiglu_limit)
        if not swiglu_limit > 0:
            raise ValueError("swiglu_limit must be positive")
    options = {
        "router_bias": router_bias,
        "n_group": n_group,
        "topk_group": topk_group,
        "routed_scaling": routed_scaling,
        "lengths": lengths,
        "swiglu_limit": swiglu_limit,
    }
    if implementation != "builtin":
        from ..providers.sonicmoe import lora as sonicmoe_lora

        support = sonicmoe_lora.supports(
            hidden, gate_up, down, compute_precision=compute_precision
        )
        if implementation == "sonicmoe" and not support:
            raise ValueError(
                f"the SonicMoE expert LoRA path does not apply here: {support.reason}"
            )
        if support:
            return sonicmoe_lora.expert_lora(
                hidden,
                residual,
                router_weight,
                gate_up,
                down,
                a13,
                b13,
                a2,
                b2,
                top_k=top_k,
                routing_mode=routing_mode,
                scale=scale,
                compute_precision=compute_precision,
                **options,
            )

    return grouped_experts(
        hidden,
        residual,
        router_weight,
        gate_up,
        down,
        gate_factors=(a13, b13),
        down_factors=(a2, b2),
        top_k=top_k,
        routing_mode=routing_mode,
        scale=scale,
        compute_precision=compute_precision,
        **options,
    )


def grouped_experts(
    hidden,
    residual,
    router_weight,
    gate_up,
    down,
    *,
    top_k,
    routing_mode,
    gate_factors=None,
    down_factors=None,
    scale=1.0,
    router_bias=None,
    n_group=1,
    topk_group=1,
    routed_scaling=1.0,
    lengths=None,
    swiglu_limit=None,
    compute_precision=None,
):
    """Grouped routing with optional expert adapters and native block-scaled banks."""
    refusal = builtin_compute_support(compute_precision, gate_up, down)
    if refusal is not None:
        raise ValueError(f"the builtin expert LoRA composition: {refusal}")
    if not has_block_experts(gate_up, down):
        gate_up, down = dequantize_expert_weights(gate_up, down, dtype=hidden.dtype)
    flat = hidden.reshape(-1, hidden.shape[-1])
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
    order, offsets, slots = layout(ids, gate_up.shape[0])
    auxiliary, counts, probability_sum = statistics(
        logits, ids, offsets, routing_mode=routing_mode, lengths=lengths
    )
    x = dispatch_rows(flat, order, slots)
    shared = (
        gate_factors is not None
        and gate_factors[0].shape[1] != gate_factors[1].shape[2]
    )
    h13 = _project(
        x, gate_up, None if shared else gate_factors, offsets, scale, compute_precision
    )
    if shared:
        h13 = shared_outer.gate_up(
            h13, flat, *gate_factors, offsets, order, slots, scale
        )
    gate, up = h13.chunk(2, -1)
    activated = swiglu(gate, up, limit=swiglu_limit)
    y = _project(
        activated,
        down,
        None if shared else down_factors,
        offsets,
        scale,
        compute_precision,
    )
    output = combine_rows(
        y, order, slots, weights, residual.reshape_as(flat).contiguous()
    )
    if shared:
        output = shared_outer.down(
            output,
            activated,
            *down_factors,
            offsets,
            order,
            slots,
            scale,
            weights=weights,
        )
    return output.reshape_as(hidden), auxiliary, counts, probability_sum
