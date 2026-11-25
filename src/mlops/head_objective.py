"""One-pass chunked output heads for installed, summed token objectives."""

from __future__ import annotations

import math

from .dispatch import resolve_implementation


def validate_projection(fp32_projection, logit_softcap):
    if type(fp32_projection) is not bool:
        raise ValueError("fp32_projection must be a boolean")
    if logit_softcap is not None and (
        type(logit_softcap) not in (int, float)
        or not math.isfinite(logit_softcap)
        or logit_softcap <= 0
    ):
        raise ValueError("logit_softcap must be finite and positive")


def head_objective(
    hidden,
    head_weight,
    targets,
    *,
    objective,
    inputs=(),
    controls=(),
    lora_a=None,
    lora_b=None,
    scale=1.0,
    chunk_size=None,
    fp32_projection=False,
    logit_softcap=None,
):
    """Return ``(loss, detached_target_logprobs)`` with bounded logits.

    ``objective="cross_entropy"`` uses row inputs ``(mask, weights)`` and no
    controls. ``objective="clipped_policy"`` uses ``(mask, weights, old_logprobs,
    advantages)`` and the scalar control ``clip_ratio``; optional reference
    logprobs and a ``reference_beta`` control add the sampled k3 penalty.
    These common objectives use fused CUDA kernels without a Python formula
    call inside the chunk loop. All inputs and controls remain runtime tensors.

    Advanced custom objectives can instead supply an installed module-level
    function taking ``(logprobs, row_inputs, controls)`` and returning
    ``(scalar_sum, dloss_dlogprobs)``. The function
    must be separable across rows: splitting rows must split the same sum.
    Each row input has the target shape; controls are scalar tensors. Neither
    is differentiated. The supplied derivative is consumed inside each chunk
    to accumulate hidden/weight gradients before releasing its logits.
    Backward only scales saved gradients. The ordinary PyTorch provider ignores
    the supplied derivative and differentiates the loss, providing an oracle.

    With `fp32_projection=True` the base projection writes FP32 logits using
    the activation's operands, as in `routing_logits`. A positive
    `logit_softcap` applies `cap * tanh(logits / cap)` in FP32 before
    normalization and includes its derivative in the saved gradients.

    For a custom function, the owner of a compiled artifact must pin its source
    and declare its allocation behavior, just as for its other custom operators.
    Cross-row statistics belong outside this operation.
    """
    validate_projection(fp32_projection, logit_softcap)
    implementation = resolve_implementation(
        "head_objective",
        hidden,
        head_weight,
        targets,
        surface="semantic",
        objective=objective,
        inputs=inputs,
        controls=controls,
        lora_a=lora_a,
        lora_b=lora_b,
        scale=scale,
        chunk_size=chunk_size,
        fp32_projection=fp32_projection,
        logit_softcap=logit_softcap,
    )
    return implementation.apply(
        hidden,
        head_weight,
        targets,
        objective=objective,
        inputs=inputs,
        controls=controls,
        lora_a=lora_a,
        lora_b=lora_b,
        scale=scale,
        chunk_size=chunk_size,
        fp32_projection=fp32_projection,
        logit_softcap=logit_softcap,
    )


__all__ = ["head_objective"]
