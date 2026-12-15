"""Quack EP with shared outer factors or a completely frozen routed bank.

Only the inner factors have home and replica slots. A row is assigned to one
compute rank by MoonEP, so each rank contributes its own dense outer products.
The owner of replicated parameters sums these exactly once across ranks.
"""

import torch
from quack.gemm_interface import gemm_act, gemm_tuned

from mlops.kernels.moe_grouped_gemm import paired_mm, paired_wgrad
from mlops.kernels.quack_moe.pointwise import _Pointwise
from mlops.kernels.quack_moe.rows import bf16_rows, down_derivative, scaled_rows
from mlops.kernels.quack_moe.swiglu_rows import swiglu_rows
from mlops.providers.sonicmoe import block_fp8

from .combine import SharedDown
from .math import LORA_GEMM, LoRAExperts


class SharedOuterExperts(LoRAExperts):
    def __init__(self, config, lora, banks):
        self.block = config.compute_precision == "fp8_block"
        self.adapt = lora.routed_experts == "shared_outer"
        if self.block:
            self.cfg, self.lora, self.banks = config, lora, banks
            self.pw = _Pointwise()
            self.group_size = config.block_activation_group_size
        else:
            super().__init__(config, lora, banks)

    def _block_weight(self, slots):
        return block_fp8.BlockWeight.from_expert_slots(slots, self.group_size)

    def up(self, x, weight, cu):
        rows = bf16_rows(x)
        low = None
        if self.adapt:
            a, b = self.banks[0].factors.compute_weights
            low = rows @ a[0].T
        if self.block:
            w = self._block_weight(weight)
            if low is None:
                h, active = block_fp8.up_projection(
                    rows,
                    w,
                    cu,
                    None,
                    limit=self.cfg.swiglu_limit,
                    group_size=self.group_size,
                )
            else:
                delta = paired_mm(low, b, cu, interleaved=True, scale=self.lora.scale)
                h, active = block_fp8.lora_up_projection(
                    rows,
                    w,
                    delta,
                    cu,
                    limit=self.cfg.swiglu_limit,
                    group_size=self.group_size,
                )
        elif (
            low is not None
            and self.cfg.compute_precision == "bf16"
            and self.cfg.swiglu_limit is None
        ):
            # Match the local SonicMoE path. Rounding the base GEMM to BF16
            # before the addition can erase small adapter contributions.
            delta = paired_mm(low, b, cu, interleaved=True, scale=self.lora.scale)
            h, active = gemm_act(
                rows,
                weight.mT,
                C=delta,
                # Each tile consumes its own addend once. Autotuning may run
                # multiple candidates, so give those a separate output.
                preact_out=None if self.cfg.gemm_tuned else delta,
                activation="swiglu",
                cu_seqlens_m=cu,
                store_preact=True,
                tuned=self.cfg.gemm_tuned,
                config=self.policy.up,
            )
        else:
            h = self._linear(x, weight, cu, config=self.policy.up)
            if low is not None:
                h = paired_mm(
                    low, b, cu, interleaved=True, base=h, scale=self.lora.scale
                )
            active = swiglu_rows(h, limit=self.cfg.swiglu_limit)
        self.pw.mask_tail(h, cu[-1:])
        self.pw.mask_tail(active, cu[-1:])
        return h, active

    def down(self, activation, weight, probabilities, cu, out):
        if (
            self.adapt
            and self.cfg.compute_precision == "bf16"
            and self.lora.rank <= out.shape[1]
        ):
            # The shared B commutes with the weighted sum. Defer it until
            # combine and reuse the communication slot for both products.
            a, b = self.banks[1].factors.compute_weights
            base = self._linear(
                activation, weight, cu, out=out, config=self.policy.down
            )
            low = self._low(activation, a, cu)
            return SharedDown(base, low, b[0], self.lora.scale)
        if self.block:
            base = block_fp8.project_down(
                activation, self._block_weight(weight), cu, group_size=self.group_size
            )
            self.pw.mask_tail(base, cu[-1:])
        else:
            base = self._linear(activation, weight, cu, config=self.policy.down)
        if self.adapt:
            a, b = self.banks[1].factors.compute_weights
            low = self._low(activation, a, cu)
            base.addmm_(low, b[0].T, alpha=self.lora.scale)
        return scaled_rows(base, probabilities, out)

    def _base_gradient(self, x, weight, cu, *, up, out=None):
        if self.block:
            result = block_fp8.input_gradient_rows(
                bf16_rows(x),
                self._block_weight(weight),
                cu,
                gate_up=up,
                group_size=self.group_size,
            )
            self.pw.mask_tail(result, cu[-1:])
            return result
        return self._linear(
            x,
            weight,
            cu,
            dgrad=True,
            out=out,
            config=self.policy.input_gradient if up else self.policy.down_backward,
        )

    def down_backward(self, dy, weight, preact, probabilities, cu):
        r = self._base_gradient(dy, weight, cu, up=False)
        if self.adapt:
            a, b = self.banks[1].factors.compute_weights
            dz = bf16_rows(dy) @ b[0]
            r = self._low(dz, a, cu, transpose=False, add=r, scale=self.lora.scale)
        return down_derivative(preact, r, probabilities, self.cfg.swiglu_limit)

    def _gate_dz(self, dy, b, cu):
        dz = paired_mm(dy, b, cu, dgrad=True, interleaved=True, scale=self.lora.scale)
        self.pw.mask_tail(dz, cu[-1:])
        return dz

    def input_gradient(self, dpreact, weight, cu, out):
        base = self._base_gradient(dpreact, weight, cu, up=True, out=out)
        if self.adapt:
            a, b = self.banks[0].factors.compute_weights
            dz = self._gate_dz(dpreact, b, cu)
            torch.addmm(base, dz, a[0], out=out)
        elif base is not out:
            out.copy_(base)
        return out

    def weight_gradient(self, x, dy, cu, bank, *, accumulate_home=False, offsets=None):
        if not self.adapt:
            return
        x, dy = bf16_rows(x), bf16_rows(dy)
        f = bank.factors
        a, b = f.compute_weights
        up = f.outer_index == 0
        # Contributions from *both* home and borrowed experts, accumulated in
        # FP32. The unused tail of the dispatch buffer must contribute zero.
        if up:
            z = x @ a[0].T
            if self.lora.scale != 1:
                z = z * self.lora.scale
            left, right = self._gate_dz(dy, b, cu).T, x
        else:
            dz = dy @ b[0]
            left, right = dy.T, self._low(x, a, cu)
        product = torch.mm(left, right, out_dtype=torch.float32)
        alpha = 1.0 if up else self.lora.scale
        if accumulate_home:
            f.outer_grad[0].add_(product, alpha=alpha)
        else:
            f.outer_grad[0].copy_(product if alpha == 1 else product.mul_(alpha))
        q = self.cfg.local_experts
        for index, bounds in enumerate((cu[: q + 1], cu[q:])):
            if bounds.data_ptr() % 16:
                bounds = bounds.clone()
            da, db = f.grad_views[index]
            add = accumulate_home and index == 0
            if up:
                paired_wgrad(z, dy, bounds, db, interleaved=True, accumulate=add)
            else:
                gemm_tuned.fn(
                    dz.T,
                    x,
                    da,
                    alpha=float(self.lora.scale),
                    config=LORA_GEMM,
                    cu_seqlens_k=bounds,
                    add_to_output=add,
                )
