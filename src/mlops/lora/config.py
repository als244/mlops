"""Precision and scaling of explicit low-rank factors."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LoRAConfig:
    rank: int = 32
    alpha: float = 32.0
    factor_dtype: torch.dtype = torch.float32

    routed_experts: str = "per_expert"
    split_projections: bool = False

    def __post_init__(self):
        if type(self.split_projections) is not bool:
            raise TypeError("split_projections must be boolean")
        if self.routed_experts not in ("per_expert", "shared_outer", "none"):
            raise ValueError("routed_experts must be per_expert, shared_outer or none")
        if type(self.rank) is not int or self.rank <= 0:
            raise ValueError("rank must be a positive integer")
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if self.factor_dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            raise ValueError("factor_dtype must be a floating dtype")

    @property
    def scale(self):
        return self.alpha / self.rank
