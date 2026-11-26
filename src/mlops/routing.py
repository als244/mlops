"""Sigmoid router selection, with correction bias used only for selection."""

import torch

from .providers.builtin.sigmoid_routing import (
    _choice,
    _stable_ids,
    _stable_normalized,
)


def sigmoid_topk(
    logits,
    correction_bias,
    top_k,
    *,
    groups=1,
    selected_groups=1,
    scale=2.5,
    normalize=True,
    stable_ties=False,
):
    if logits.ndim != 2 or correction_bias.shape != (logits.shape[-1],):
        raise ValueError(
            "Expected logits [tokens, experts] and correction_bias [experts]"
        )
    experts = logits.shape[-1]
    if groups < 1 or experts % groups or not 1 <= selected_groups <= groups:
        raise ValueError("Invalid expert grouping")
    if not 1 <= top_k <= selected_groups * (experts // groups):
        raise ValueError("top_k exceeds the selected expert capacity")
    if logits.dtype != torch.float32:
        raise ValueError(
            "Router logits must be computed in FP32, not cast after a low-precision projection"
        )
    if groups > 1 and experts // groups < 2:
        raise ValueError("Grouped selection requires at least two experts per group")
    if stable_ties and normalize:
        return _stable_normalized(
            logits, correction_bias, top_k, groups, selected_groups, scale
        )
    scores = logits.sigmoid()
    choice = _choice(scores, correction_bias, groups, selected_groups)
    if stable_ties:
        ids = _stable_ids(choice, top_k)
    else:
        ids = choice.topk(top_k, dim=-1, sorted=False).indices
    weights = scores.gather(-1, ids)
    if normalize:
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    return ids, weights * scale


__all__ = ["sigmoid_topk"]
