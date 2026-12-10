"""Use the shared full-precision MoE router and count the routes MoonEP consumes."""

import torch
from torch import Tensor

from ...kernels import moe_router


def _mode(normalize):
    return "topk_then_softmax" if normalize else "softmax_then_topk"


@torch.library.custom_op("mlops_ep_quack_router::forward", mutates_args=())
def route_op(logits: Tensor, k: int, normalize: bool) -> tuple[Tensor, Tensor, Tensor]:
    with torch.cuda.nvtx.range("moon_quack/routing/topk_softmax"):
        scores, ids = moe_router.route(
            logits,
            k,
            _mode(normalize),
            weight_precision="float32",
        )
    with torch.cuda.nvtx.range("moon_quack/routing/frequency"):
        frequency = moe_router.expert_frequency(ids, logits.shape[1])
    return scores, ids, frequency


@route_op.register_fake
def route_fake(logits, k, normalize):
    return (
        logits.new_empty((logits.shape[0], k), dtype=torch.float32),
        logits.new_empty((logits.shape[0], k), dtype=torch.int32),
        logits.new_empty((logits.shape[1],), dtype=torch.int32),
    )


@torch.library.custom_op("mlops_ep_quack_router::backward", mutates_args=())
def route_backward(
    logits: Tensor, scores: Tensor, ids: Tensor, dp: Tensor, normalize: bool
) -> Tensor:
    with torch.cuda.nvtx.range("moon_quack/routing/backward"):
        return moe_router.route_backward(dp, scores, ids, logits, _mode(normalize)).to(
            logits.dtype
        )


@route_backward.register_fake
def route_backward_fake(logits, scores, ids, dp, normalize):
    return torch.empty_like(logits)


def _setup(ctx, inputs, output):
    logits, _, ctx.normalize = inputs
    scores, ids, frequency = output
    ctx.save_for_backward(logits, scores, ids)
    ctx.mark_non_differentiable(ids, frequency)
    ctx.set_materialize_grads(False)


def _backward(ctx, dp, _ids, _frequency):
    if dp is None:
        return None, None, None
    return route_backward(*ctx.saved_tensors, dp, ctx.normalize), None, None


route_op.register_autograd(_backward, setup_context=_setup)
