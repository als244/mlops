"""Frozen QuackMoE base with sharded or shared-outer adapters."""

import torch

from ...lora import LoRAConfig, signature
from ..config import config_signature
from ..layer import QuackMoE
from ..parameters.initialization import compute_parameter
from ..registry import _runtime
from .operators import forward
from .parameters import independent_factors


class QuackMoELoRA(QuackMoE):
    def __init__(self, config, ep_group=None, *, buffer, lora=None, device=None):
        self.lora_config = lora or LoRAConfig()
        super().__init__(config, ep_group, buffer=buffer, device=device)
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        for prefix, bank in zip(("gate_up", "down"), _runtime(self._handle).banks):
            if bank.factors is None:
                continue
            bank.factors.initialize()
            for suffix, value in zip(("a", "b"), bank.factors.parameter_data):
                if config.share_expert_banks:
                    value = value.clone(memory_format=torch.contiguous_format)
                self.register_parameter(
                    f"lora_{prefix}_{suffix}",
                    compute_parameter(value, self.lora_config.gradient_dtype),
                )
        self._spec = signature(config_signature(self.config), self.lora_config)
        if self.lora_config.routed_experts == "shared_outer":
            self.synchronize_replicated_parameters()

    @classmethod
    def from_resource(cls, config, name, *, lora=None, device="meta"):
        """Declare frozen expert shards and trainable factors without live resources.

        Bind ``resource_spec`` through the named-resource factory before execution.
        Parameter initialization/loading and movement remain caller-owned.
        """
        layer = cls._from_resource(config, name, device=device)
        layer.lora_config = lora or LoRAConfig()
        layer.requires_grad_(False)
        independent_factors(layer, config, layer.lora_config, device)
        layer._spec = signature(config_signature(config), layer.lora_config)
        return layer

    def _create_runtime(self, config, group, device, buffer):
        from .runtime import LoRARuntime

        return LoRARuntime(config, self.lora_config, group, device, buffer)

    def replicated_parameters(self):
        yield from super().replicated_parameters()
        if self.lora_config.routed_experts == "shared_outer" and hasattr(
            self, "lora_gate_up_a"
        ):
            yield self.lora_gate_up_a
            yield self.lora_down_b

    def lora_parameters(self):
        if self.lora_config.routed_experts == "none":
            return
        for name in ("lora_gate_up_a", "lora_gate_up_b", "lora_down_a", "lora_down_b"):
            yield getattr(self, name)

    def _call_experts(self, flat, p, ids, hist):
        shared = (
            []
            if self.shared_gate_weight is None
            else [
                w.to(torch.bfloat16)
                for w in (
                    self.shared_gate_weight,
                    self.shared_up_weight,
                    self.shared_down_weight,
                )
            ]
        )
        y, _ = forward(
            flat,
            p,
            ids,
            list(self.expert_parameters()),
            list(self.lora_parameters()),
            hist,
            shared,
            self._handle,
            self._spec,
        )
        return y

    def synchronize_replicated_gradients(self):
        """Standalone use only. LocalMotion reduces these like other replicas."""
        if self.lora_config.routed_experts == "shared_outer":
            if self._portable:
                raise RuntimeError("portable gradients are reduced by their owner")
            import torch.distributed as dist

            for p in (self.lora_gate_up_a, self.lora_down_b):
                if p.grad is None:
                    p.grad = torch.zeros_like(
                        p._data if hasattr(p, "_data") else p,
                        dtype=self.lora_config.gradient_dtype,
                    )
                dist.all_reduce(p.grad, group=self.ep_group)

    def compute_state_report(self):
        return {
            "backend": "quack",
            "training": "lora",
            "precision": self.config.compute_precision,
            "block_activation_group_size": self.config.block_activation_group_size,
            "weight_orientations": 2
            if self.config.compute_precision == "fp8_current"
            else 1,
            "lora_rank": self.lora_config.rank,
            "lora_scale": self.lora_config.scale,
            "routed_experts": self.lora_config.routed_experts,
            "lora_gradient_dtype": str(self.lora_config.gradient_dtype),
            "frozen_base_gradients": False,
            "gpu_fp32_master_bytes": 0,
            "token_chunks": self.config.num_chunks,
            "activation_transport": self.config.activation_transport,
        }
