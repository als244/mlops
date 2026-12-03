"""AdamW with a live host gradient scale and an optional compute-weight output."""

import torch

from ...dispatch.costs import flop_formula
from ...kernels.adamw import adamw_master_out_raw
from .adamw import _settings, _update_flops


@torch.library.custom_op(
    "mlops::fused_adamw_",
    mutates_args=("parameter", "exp_avg", "exp_avg_sq", "step", "compute_weight"),
)
def fused_adamw_(
    parameter: torch.Tensor,
    gradient: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    step: torch.Tensor,
    compute_weight: torch.Tensor | None,
    gradient_scale: torch.Tensor | None,
    lr: torch.Tensor,
    beta1: torch.Tensor,
    beta2: torch.Tensor,
    eps: torch.Tensor,
    weight_decay: torch.Tensor,
    maximize: bool,
    parameter_stochastic: bool,
    opt_state_stochastic: bool,
    rounding_salt: torch.Tensor,
) -> None:
    """Apply a live host scale and mirror the updated master into a dense compute weight."""
    if gradient_scale is not None and (
        gradient_scale.device.type != "cpu"
        or gradient_scale.ndim != 0
        or gradient_scale.dtype != torch.float32
    ):
        raise ValueError("gradient_scale must be a scalar FP32 CPU tensor")
    weight = parameter if compute_weight is None else compute_weight
    adamw_master_out_raw(
        weight,
        parameter,
        gradient,
        exp_avg,
        exp_avg_sq,
        step,
        **_settings(
            1.0 if gradient_scale is None else gradient_scale,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            maximize,
            parameter_stochastic,
            opt_state_stochastic,
            rounding_salt,
        ),
        fuse_scale_and_copy=True,
        out=(weight, parameter, exp_avg, exp_avg_sq, step),
    )


@fused_adamw_.register_fake
def _fused_adamw_fake(*args, **kwargs):
    del args, kwargs


flop_formula(fused_adamw_)(_update_flops)
