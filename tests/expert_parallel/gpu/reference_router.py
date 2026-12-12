"""Check the common EP router against the same PyTorch equations on both backends."""

import torch

from mlops.expert_parallel.reference import (
    router_logits,
    routing_probabilities,
)


def relative_rms(actual, expected):
    a, b = actual.detach().float().cpu(), expected.detach().float().cpu()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return float(
        (a - b).square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-12)
    )


def check_router(layer, x):
    """Check routing independently, then freeze IDs/probabilities for experts.

    A tied top-k cutoff may select different expert IDs. Validate the selected
    logit values and compare probabilities/derivatives in the implementation's ID
    order, so ties cannot change which experts the expert oracle evaluates.
    """
    config = layer.config
    ids, probabilities, *_ = layer.route(x)
    value = x.detach().clone().requires_grad_()
    weight = layer.router_weight.detach().dequantize().clone().requires_grad_()
    logits = router_logits(value, weight, dtype=config.router_weight_grad_dtype)
    reference_ids = logits.topk(config.top_k, dim=-1).indices
    selected = logits.gather(-1, ids.long()).sort(-1).values
    expected = logits.gather(-1, reference_ids.long()).sort(-1).values
    torch.testing.assert_close(selected, expected, atol=0, rtol=0)
    assert bool((ids.sort(-1).values.diff(dim=-1) > 0).all()), "Duplicate expert IDs"
    reference_p = routing_probabilities(
        logits, ids, renormalize_topk=config.renormalize_topk
    )
    cotangent = torch.randn_like(probabilities)
    actual_grads = torch.autograd.grad(
        probabilities, (x, layer.router_weight), cotangent
    )
    reference_grads = torch.autograd.grad(reference_p, (value, weight), cotangent)
    errors = {"probabilities": relative_rms(probabilities, reference_p)}
    errors.update(
        {
            name: relative_rms(a, b)
            for name, a, b in zip(("dx", "drouter"), actual_grads, reference_grads)
        }
    )
    assert errors["probabilities"] < 1e-5, errors
    assert max(errors.values()) < 0.025, errors
    return (
        ids.detach(),
        probabilities.detach().requires_grad_(),
        {
            "status": "PASS",
            "relative_rms": errors,
            "differing_id_slots": int((ids.long() != reference_ids.long()).sum()),
            "selected_logit_values_exact": True,
        },
    )
