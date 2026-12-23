"""Registration for non-differentiable pooled causal index selection."""

import torch

from ...dispatch import attention_costs as costs
from ...dispatch.costs import flop_formula
from ...dispatch.registry import Implementation, SupportResult, register_implementation
from ...kernels import pooled_indexer as kernels


@torch.library.custom_op("mlops::pooled_topk_builtin_triton", mutates_args=())
def _select(
    q: torch.Tensor,
    key: torch.Tensor,
    gates: torch.Tensor,
    head_weights: torch.Tensor,
    position_bias: torch.Tensor,
    boundaries: torch.Tensor,
    top_k: int,
    context: str = "",
) -> torch.Tensor:
    if context:
        from ...kernels.pooled_indexer_runtime import pooled_topk
        from .context_parallel import query_start

        return pooled_topk(
            q,
            key,
            gates,
            head_weights,
            position_bias,
            boundaries,
            top_k,
            origin=query_start(context, q.shape[0], key.shape[0]),
        )
    return kernels.pooled_topk(
        q, key, gates, head_weights, position_bias, boundaries, top_k
    )


@_select.register_fake
def _fake(q, key, gates, head_weights, position_bias, boundaries, top_k, context=""):
    return torch.empty(
        (q.shape[0], top_k + position_bias.shape[0] - 1),
        device=q.device,
        dtype=torch.int32,
    )


def _supports(
    q,
    key,
    gates,
    head_weights,
    position_bias,
    boundaries,
    *,
    top_k=2048,
    surface,
    **_kwargs,
):
    if surface == "explicit":
        return SupportResult.no("pooled selection is non-differentiable")
    if kernels.triton is None:
        return SupportResult.no("pooled selection requires Triton")
    if not all(t.is_cuda for t in (q, key, gates, head_weights, position_bias)):
        return SupportResult.no("pooled selection payloads require CUDA")
    if boundaries.device.type != "cpu" and boundaries.device != q.device:
        return SupportResult.no("boundaries must be on CPU or the payload CUDA device")
    if q.shape[-1] > 256:
        return SupportResult.no("pooled selection scores a width of at most 256")
    return SupportResult.yes()


def apply(
    q, key, gates, head_weights, position_bias, boundaries, *, top_k=2048, context=""
):
    return _select(
        q, key, gates, head_weights, position_bias, boundaries, top_k, context
    )


@flop_formula(_select)
def _flops(
    q, key, gates, head_weights, position_bias, boundaries, top_k, context="", **_kwargs
):
    return costs.pooled_topk(
        q, key, gates, head_weights, position_bias, boundaries, top_k=top_k
    ).logical_flops


IMPLEMENTATION = register_implementation(
    Implementation(
        "pooled_topk",
        "builtin.pooled_topk.triton",
        "builtin",
        100,
        False,
        _supports,
        apply,
    )
)
