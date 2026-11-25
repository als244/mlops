"""Sigmoid router selection, with correction bias used only for selection."""

import torch
from torch.nn.functional import logsigmoid

from .dispatch.costs import flop_formula


def _choice(scores, correction_bias, groups, selected_groups):
    # Selection is discrete. The correction bias only affects expert IDs.
    choice = scores.detach() + correction_bias.detach().float()
    if groups == 1:
        return choice
    width = choice.shape[-1] // groups
    group_scores = choice.unflatten(-1, (groups, width)).topk(2, dim=-1).values.sum(-1)
    selected = group_scores.topk(selected_groups, dim=-1, sorted=False).indices
    keep = torch.zeros_like(group_scores, dtype=torch.bool).scatter(1, selected, True)
    return choice.masked_fill(~keep.repeat_interleave(width, dim=-1), float("-inf"))


def _stable_ids(choice, k):
    # Ties resolve in order of ascending expert ID.
    return choice.argsort(dim=-1, descending=True, stable=True)[..., :k].contiguous()


@torch.library.custom_op("mlops::stable_normalized_sigmoid_topk", mutates_args=())
def _stable_normalized(
    logits: torch.Tensor,
    correction_bias: torch.Tensor,
    k: int,
    groups: int,
    selected_groups: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep normalized mixture weights identical across saved and recomputed forwards."""
    ids = _stable_ids(
        _choice(logits.sigmoid(), correction_bias, groups, selected_groups), k
    )
    selected = logsigmoid(logits.gather(-1, ids))
    weights = (selected - selected.logsumexp(-1, keepdim=True)).exp() * scale
    return ids, weights


@_stable_normalized.register_fake
def _stable_fake(logits, correction_bias, k, groups, selected_groups, scale):
    shape = (logits.shape[0], k)
    return logits.new_empty(shape, dtype=torch.int64), logits.new_empty(shape)


def _stable_context(ctx, inputs, output):
    logits, _, _, _, _, ctx.scale = inputs
    ids, _ = output
    ctx.mark_non_differentiable(ids)
    ctx.save_for_backward(logits, ids)


def _stable_backward(ctx, grad_ids, grad_weights):
    logits, ids = ctx.saved_tensors
    selected = logits.gather(-1, ids)
    logp = logsigmoid(selected)
    prob = (logp - logp.logsumexp(-1, keepdim=True)).exp()
    centered = grad_weights - (prob * grad_weights).sum(-1, keepdim=True)
    grad = centered * prob * ctx.scale * (-selected).sigmoid()
    return torch.zeros_like(logits).scatter(-1, ids, grad), None, None, None, None, None


_stable_normalized.register_autograd(_stable_backward, setup_context=_stable_context)


@flop_formula(_stable_normalized)
def _stable_flops(
    logits, correction_bias, k, groups, selected_groups, scale, *, out_val=None
):
    # Grouped selection adds the top two scores of each group before ranking.
    return 5 * logits.numel() + logits.shape[0] * (
        8 * k + (groups if groups > 1 else 0)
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
