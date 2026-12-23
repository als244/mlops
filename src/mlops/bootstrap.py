"""Register the package's custom operators before artifact loading.

The implementation catalog registers the operators of every implementation
adapter. The modules below own additional attention, normalization, routing,
expert and LoRA operators. Expert-parallel operators register when the modules
defining them are imported, and accessing a layer class imports its own.
"""

from importlib import import_module

from .providers import ensure_implementations_registered

_OPERATOR_MODULES = (
    "mlops.providers.builtin.context_parallel",
    "mlops.providers.fla.context_kda",
    "mlops.providers.builtin.fused_adamw",
    "mlops.providers.builtin.attention_residual",
    "mlops.providers.builtin.relative_attention",
    "mlops.providers.builtin.projected_relative_attention",
    "mlops.providers.builtin.inkling_activation",
    "mlops.providers.builtin.dynamic_residual_conv",
    "mlops.providers.builtin.message_gate",
    "mlops.providers.builtin.l2_clip",
    "mlops.providers.builtin.rms_transforms",
    "mlops.providers.builtin.sigmoid_routing",
    "mlops.kernels.router_op",
    "mlops.providers.builtin.groupwise_experts",
    "mlops.lora.block_projection",
    "mlops.lora.grouped",
    "mlops.lora.shared_outer",
    "mlops.providers.routed_rows",
    "mlops.providers.sonicmoe.lora",
    "mlops.providers.sonicmoe.lora_destinations",
    "mlops.sequential_moe.experts.autograd",
    "mlops.sequential_moe.experts.operators",
    "mlops.sequential_moe.experts.reuse",
    "mlops.sequential_moe.precision.linear",
    "mlops.sequential_moe.router",
    "mlops.sequential_moe.routing",
    "mlops.sequential_moe.shared",
)


ensure_implementations_registered()
for _module_name in _OPERATOR_MODULES:
    import_module(_module_name)


__all__ = []
