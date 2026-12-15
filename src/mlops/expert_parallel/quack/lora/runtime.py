"""LoRA specialization of the existing chunk/stream scheduler."""

import torch.distributed as dist

from ...lora import signature
from ..config import config_signature
from ..runtime import _Runtime
from ..shared_expert import frozen_shared_math
from ..weights import _Bank
from .combine import SharedProjection
from .math import LoRAExperts
from .parameters import token_outer_gradients
from .storage import FactorBank


class ProjectionBank(_Bank):
    def __init__(self, config, lora, rank, group, out_features, in_features, device):
        super().__init__(
            config, rank, group, out_features, in_features, device, trainable=False
        )
        self.factors = (
            None
            if lora.routed_experts == "none"
            else FactorBank(
                config, lora, rank, group, out_features, in_features, device
            )
        )

    def publish(self, weights):
        self.weight_state.publish(weights[0])
        if self.factors is not None:
            self.factors.publish(weights[1:])

    def prepare_grad_scratch(self):
        if self.factors is not None:
            self.factors.prepare_grad_scratch()

    def reduce(self, plan, ctx):
        if self.factors is not None:
            self.factors.reduce(plan, ctx)

    def grad_result(self, weights):
        return [] if self.factors is None else self.factors.grad_result()

    def external_tensors(self):
        return super().external_tensors() + (
            [] if self.factors is None else self.factors.external_tensors()
        )


class LoRARuntime(_Runtime):
    def __init__(self, config, lora, group, device, buffer):
        self.lora = lora
        specs = [None] * config.ep_size
        dist.all_gather_object(
            specs, signature(config_signature(config), lora), group=group
        )
        if len(set(specs)) != 1:
            raise ValueError("Every EP rank must use the same LoRA configuration")
        super().__init__(config, group, device, buffer)

    def _make_math(self):
        if self.lora.routed_experts != "per_expert":
            from .shared_outer import SharedOuterExperts

            return SharedOuterExperts(self.chunk_cfg, self.lora, self.banks)
        if self.cfg.compute_precision == "fp8_block":
            from .block_math import BlockLoRAExperts

            return BlockLoRAExperts(self.chunk_cfg, self.lora, self.banks)
        return LoRAExperts(self.chunk_cfg, self.lora, self.banks)

    def _combine(self, streams, chunk, value, dp=None, *, probabilities=None):
        if isinstance(value, SharedProjection):
            return value.combine(
                streams, chunk, self.rank_sync, probabilities=probabilities, dp=dp
            )
        return super()._combine(streams, chunk, value, dp)

    def _join_outputs(self, outputs, saved):
        if not isinstance(outputs[0], SharedProjection):
            return super()._join_outputs(outputs, saved)
        output, low = SharedProjection.project(outputs)
        if saved is not None and token_outer_gradients(self.cfg, self.lora):
            saved.append(low)
        return output

    def _backward_outputs(self, outputs, weights, x, dy, extra_state):
        if extra_state is None:
            return super()._backward_outputs(outputs, weights, x, dy, extra_state)
        dx, dz = SharedProjection.project(outputs)
        self.math.outer_gradients(x, dy, extra_state, dz)
        return dx, [b.grad_result(w) for b, w in zip(self.banks, weights)]

    def _make_bank(self, out_features, in_features):
        return ProjectionBank(
            self.cfg,
            self.lora,
            self.rank,
            self.group,
            out_features,
            in_features,
            self.device,
        )

    def _check_inputs(self, x, p, ids, params):
        super()._check_inputs(x, p, ids, [w[0] for w in params])

    def _prefetch(self, streams, chunk, phase):
        with streams.range(f"{phase}.{chunk.index}.prefetch", communication=True):
            for bank in self.banks:
                bank.weight_state.prefetch_slots(chunk.slots)
                if bank.factors is not None:
                    bank.factors.prefetch_slots(chunk.slots)
            chunk.ready = streams.comm.record_event()

    def _shared_math(self):
        return frozen_shared_math(self.cfg.swiglu_limit)

    def _parameters(self, base, factors):
        if self.cfg.compute_precision == "bf16":
            weights = base
        else:
            count = 2 if self.cfg.compute_precision == "fp8_block" else 4
            weights = (base[:count], base[count:])
        return [(w, *factors[2 * i : 2 * i + 2]) for i, w in enumerate(weights)]

    def lora_forward(self, x, p, ids, base, factors, hist, shared):
        return self.forward(
            x,
            p,
            ids,
            hist,
            *self._parameters(base, factors),
            shared_weights=shared or None,
        )

    def lora_backward(self, dy, base, factors, state, x, shared):
        z = None
        if token_outer_gradients(self.cfg, self.lora):
            index = self.cfg.num_chunks * self.state_stride
            z = state[index]
            state = state[:index] + state[index + 1 :]
        result = self.backward(
            dy,
            *self._parameters(base, factors),
            state,
            x=x,
            extra_state=z,
            shared_weights=shared or None,
        )
        dx, dp, gradients = result[:3]
        return dx, dp, [g for pair in gradients for g in pair]
