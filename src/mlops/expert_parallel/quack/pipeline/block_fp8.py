"""Routed projections and input gradients on checkpoint-format FP8 weights.

Weight gradients accumulate in ordinary checkpoint order using BF16 activations.
Both the projection and its transposed product read the same packed weight.
"""

from mlops.kernels.quack_moe.pointwise import _Pointwise
from mlops.kernels.quack_moe.rows import bf16_rows, down_derivative, scaled_rows
from mlops.providers.sonicmoe.block_fp8 import (
    BlockWeight,
    input_gradient_rows,
    project_down,
    up_projection,
)

from .bf16 import ChunkExperts


class BlockExperts(ChunkExperts):
    needs_host_offsets = False

    def __init__(self, config, gate_up_bank):
        super().__init__(tuned=config.gemm_tuned, model_config=config)
        self.group_size = config.block_activation_group_size
        self.gate_up_bank = gate_up_bank
        self.pw = _Pointwise()

    def up(self, x, weight, cu):
        h, activation = up_projection(
            bf16_rows(x),
            BlockWeight.from_expert_slots(weight, self.group_size),
            cu,
            None,
            group_size=self.group_size,
        )
        self.pw.mask_tail(h, cu[-1:])
        self.pw.mask_tail(activation, cu[-1:])
        return h, activation

    def down(self, activation, weight, probabilities, cu, out):
        y = project_down(
            activation,
            BlockWeight.from_expert_slots(weight, self.group_size),
            cu,
            group_size=self.group_size,
        )
        self.pw.mask_tail(y, cu[-1:])
        return scaled_rows(y, probabilities, out)

    def down_backward(self, dy, weight, preact, probabilities, cu):
        r = input_gradient_rows(
            bf16_rows(dy),
            BlockWeight.from_expert_slots(weight, self.group_size),
            cu,
            group_size=self.group_size,
        )
        self.pw.mask_tail(r, cu[-1:])
        return down_derivative(preact, r, probabilities)

    def input_gradient(self, dpreact, weight, cu, out):
        dx = input_gradient_rows(
            dpreact,
            BlockWeight.from_expert_slots(weight, self.group_size),
            cu,
            gate_up=True,
            out=out,
            group_size=self.group_size,
        )
        self.pw.mask_tail(dx, cu[-1:])
        return dx

    def weight_gradient(self, x, dy, cu, bank, *, accumulate_home=False, offsets=None):
        x, dy = bf16_rows(x), bf16_rows(dy)
        if bank is self.gate_up_bank:
            # The activation's adjacent gate/up columns become weight rows in
            # checkpoint order. Reorder only the routed rows, never a full bank.
            dy = dy.reshape(dy.shape[0], -1, 2).transpose(1, 2).reshape_as(dy)
        return super().weight_gradient(
            x, dy, cu, bank, accumulate_home=accumulate_home, offsets=offsets
        )
