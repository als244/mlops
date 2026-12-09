"""Low-rank dense projections without constructing a dense weight update."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..dispatch.costs import flop_formula
from ..modules import _LanguageHeadOperations


@torch.library.custom_op("mlops::lora_projection_add", mutates_args=())
def _projection_add(
    base: torch.Tensor, inner: torch.Tensor, weight: torch.Tensor, scale: float
) -> torch.Tensor:
    from ..kernels.lora_linear import projection_add

    return projection_add(base, inner, weight, scale)


@_projection_add.register_fake
def _fake_projection_add(base, inner, weight, scale):
    return base.new_empty(base.shape)


def _projection_context(ctx, inputs, output):
    _, inner, weight, ctx.scale = inputs
    ctx.save_for_backward(
        inner if ctx.needs_input_grad[2] else None,
        weight if ctx.needs_input_grad[1] else None,
    )


def _projection_grad(ctx, grad):
    inner, weight = ctx.saved_tensors
    dbase = grad if ctx.needs_input_grad[0] else None
    if inner is None and weight is None:
        return dbase, None, None, None
    scaled = grad if ctx.scale == 1.0 else grad * ctx.scale
    di = scaled @ weight if weight is not None else None
    dw = None
    if inner is not None:
        flat_inner = inner.reshape(-1, inner.shape[-1])
        dw = scaled.reshape(flat_inner.shape[0], scaled.shape[-1]).T @ flat_inner
    return dbase, di, dw, None


_projection_add.register_autograd(_projection_grad, setup_context=_projection_context)


@flop_formula(_projection_add)
def _projection_flops(base, inner, weight, scale, **_kwargs):
    return base.numel() * (2 * weight.shape[1] + 1 + int(scale != 1.0))


class LoRALinear(nn.Module):
    """Reuse a Linear's parameter objects and names; add A and zero-initialized B.

    apply_lora controls base trainability. Factors are stored at factor_dtype
    and compute at the activation dtype, with ordinary autograd through casts.
    """

    def __init__(self, base, config):
        super().__init__()
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight, self.bias = base.weight, base.bias
        self.lora_config = config
        self._base_reset = type(base).reset_parameters
        if hasattr(base, "initializer_range"):
            self.initializer_range = base.initializer_range
        options = {"device": base.weight.device, "dtype": config.factor_dtype}
        self.lora_a = nn.Parameter(
            torch.empty(config.rank, self.in_features, **options)
        )
        self.lora_b = nn.Parameter(
            torch.empty(self.out_features, config.rank, **options)
        )
        self.reset_lora_parameters()
        self.train(base.training)

    def reset_lora_parameters(self):
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)

    def reset_parameters(self):
        # Used only when a caller explicitly initializes/materializes a model.
        # Conversion itself never resets or copies the existing base weights.
        self._base_reset(self)
        self.reset_lora_parameters()

    def _add_adapter(self, inputs, base):
        inner = F.linear(inputs, self.lora_a.to(inputs.dtype))
        weight = self.lora_b.to(inputs.dtype)
        scale = self.lora_config.scale
        if (
            base.is_cuda
            and base.dtype in (torch.float16, torch.bfloat16)
            and inner.dtype == weight.dtype == base.dtype
            and 1 <= weight.shape[1] <= 32
            and base.is_contiguous()
            and inner.is_contiguous()
            and weight.is_contiguous()
            and torch.cuda.get_device_capability(base.device)[0] >= 8
        ):
            return _projection_add(base, inner, weight, scale)
        update = F.linear(inner, weight)
        return base + (update if scale == 1.0 else scale * update)

    def forward(self, inputs):
        return self._add_adapter(inputs, F.linear(inputs, self.weight, self.bias))


class LoRAHead(_LanguageHeadOperations, LoRALinear):
    """Preserve the base head's projection, softcap and bounded training path."""

    def __init__(self, base, config):
        super().__init__(base, config)
        self.fp32_projection = getattr(base, "fp32_projection", False)
        self.logit_softcap = getattr(base, "logit_softcap", None)
