"""Small model-building modules backed by MLOps operations."""

import torch
from torch import nn
from torch.nn import functional as F

from .head import head_loss
from .head_objective import head_objective, validate_projection
from .kernels.head import loss_normalizer
from .lora_head import lora_head_loss


class _LanguageHeadOperations:
    """Shared logits and bounded objectives for plain and LoRA language heads."""

    def forward(self, hidden):
        if not self.fp32_projection and self.logit_softcap is None:
            return super().forward(hidden)
        if self.fp32_projection:
            from .providers.routed_rows import routing_logits

            flat = hidden.reshape(-1, self.in_features)
            logits = routing_logits(flat, self.weight).reshape(
                *hidden.shape[:-1], self.out_features
            )
        else:
            logits = F.linear(hidden, self.weight.to(hidden.dtype))
        if hasattr(self, "lora_config"):
            logits = self._add_adapter(hidden, logits)
        if self.logit_softcap is not None:
            logits = self.logit_softcap * (logits.float() / self.logit_softcap).tanh()
        return logits

    def objective(
        self, hidden, targets, *, objective, inputs=(), controls=(), chunk_size=None
    ):
        """Consume each vocabulary block and accumulate just the requested gradients."""
        weight = self.weight
        if self.logit_softcap is not None and not self.fp32_projection:
            weight = weight.to(hidden.dtype)
        adapter = getattr(self, "lora_config", None)
        return head_objective(
            hidden,
            weight,
            targets,
            objective=objective,
            inputs=inputs,
            controls=controls,
            chunk_size=chunk_size,
            lora_a=getattr(self, "lora_a", None),
            lora_b=getattr(self, "lora_b", None),
            scale=adapter.scale if adapter is not None else 1.0,
            fp32_projection=self.fp32_projection,
            logit_softcap=self.logit_softcap,
        )

    def loss(
        self, hidden, targets, *, chunk_size=None, valid_rows=None, reduction="mean"
    ):
        if self.fp32_projection or self.logit_softcap is not None:
            denominator = loss_normalizer(targets.numel(), valid_rows, reduction)
            valid = targets >= 0
            weights = torch.full_like(targets, 1 / denominator, dtype=torch.float32)
            loss, _ = self.objective(
                hidden,
                torch.where(valid, targets, 0),
                objective="cross_entropy",
                inputs=(valid, weights),
                chunk_size=chunk_size,
            )
            return loss
        if hasattr(self, "lora_config"):
            return lora_head_loss(
                hidden,
                self.weight,
                self.lora_a,
                self.lora_b,
                targets,
                scale=self.lora_config.scale,
                chunk_size=chunk_size,
                valid_rows=valid_rows,
                reduction=reduction,
            )
        return head_loss(
            hidden,
            self.weight,
            targets,
            chunk_size=chunk_size,
            valid_rows=valid_rows,
            reduction=reduction,
        )


class LanguageModelHead(_LanguageHeadOperations, nn.Linear):
    """Bias-free logits and bounded token objectives with the same projection.

    Optional FP32 projection writes activation-precision products with FP32 sums
    and output. A positive logit softcap applies in FP32 after adding any adapter.
    Both settings carry through ordinary head LoRA conversion.
    """

    def __init__(
        self,
        in_features,
        out_features,
        *,
        device=None,
        dtype=None,
        fp32_projection=False,
        logit_softcap=None,
    ):
        validate_projection(fp32_projection, logit_softcap)
        super().__init__(
            in_features, out_features, bias=False, device=device, dtype=dtype
        )
        self.fp32_projection = fp32_projection
        self.logit_softcap = logit_softcap


__all__ = ["LanguageModelHead"]
