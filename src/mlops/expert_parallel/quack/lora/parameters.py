"""LoRA factors owned by a module, independently of live expert banks."""

import torch

from ..parameters.initialization import compute_parameter


def token_outer_gradients(config, lora):
    """Both low-rank vectors must fit the mapped row and use BF16 inputs."""
    return (
        lora.routed_experts == "shared_outer"
        and config.compute_precision == "bf16"
        and config.activation_transport == "bf16"
        and 2 * lora.rank <= config.feature_dim
    )


@torch.no_grad()
def initialize(a, b, lora):
    initial = torch.empty(
        a.shape,
        dtype=lora.initialization_dtype,
        device="meta" if a.is_meta else "cpu",
    )
    for expert in initial:
        torch.nn.init.xavier_uniform_(expert)
    a.copy_(initial)
    b.zero_()


def independent_factors(layer, config, lora, device):
    if lora.routed_experts == "none":
        return
    from ....lora.experts import factor_shapes

    shapes = iter(
        factor_shapes(
            (config.local_experts, 2 * config.expert_hidden_dim, config.feature_dim),
            (config.local_experts, config.feature_dim, config.expert_hidden_dim),
            lora.rank,
            lora.routed_experts,
        )
    )
    for prefix in ("gate_up", "down"):
        a = torch.empty(next(shapes), dtype=lora.compute_dtype, device=device)
        b = torch.empty(next(shapes), dtype=lora.compute_dtype, device=device)
        initialize(a, b, lora)
        for suffix, value in (("a", a), ("b", b)):
            layer.register_parameter(
                f"lora_{prefix}_{suffix}", compute_parameter(value, lora.gradient_dtype)
            )
