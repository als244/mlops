"""Token routing shared by BF16 and adapter expert projections."""

from ..lora.routing import routing, routing_logits
from ..lora.routing import statistics as summarize

__all__ = ["route_tokens", "summarize"]


def route_tokens(
    flat,
    router_weight,
    *,
    top_k,
    routing_mode,
    router_bias,
    n_group,
    topk_group,
    routed_scaling,
    lengths,
):
    """Keep selected IDs and scores in token order, independent of the GEMMs.

    The custom ops retain their original names for saved graph compatibility.
    Only the provider's permutation is local to a particular row slice.
    """
    if lengths is not None and (
        not lengths or min(lengths) <= 0 or sum(lengths) != flat.shape[0]
    ):
        raise ValueError("MoE lengths must be positive and cover every hidden row")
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
    return logits, weights, ids
