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
def _projection_flops(base, inner, weight, scale, parts=None, **_kwargs):
    return base.numel() * (2 * weight.shape[1] + 1 + int(scale != 1.0))


@torch.library.custom_op("mlops::lora_split_projection_add", mutates_args=())
def _split_add(
    base: torch.Tensor,
    inner: torch.Tensor,
    weight: torch.Tensor,
    scale: float,
    parts: list[int],
) -> torch.Tensor:
    from ..kernels.lora_linear import projection_add

    return projection_add(base, inner, weight, scale, parts)


@_split_add.register_fake
def _split_fake(base, inner, weight, scale, parts):
    return torch.empty_like(base)


def _split_context(ctx, inputs, output):
    _, inner, weight, ctx.scale, ctx.parts = inputs
    ctx.save_for_backward(inner, weight)


def _split_grad(ctx, grad):
    inner, weight = ctx.saved_tensors
    dz, dw = [], []
    for g, z, w in zip(
        grad.split(ctx.parts, -1),
        inner.chunk(len(ctx.parts), -1),
        weight.split(ctx.parts, 0),
        strict=True,
    ):
        if ctx.needs_input_grad[1]:
            dz.append(g @ w)
        if ctx.needs_input_grad[2]:
            dw.append(g.reshape(-1, g.shape[-1]).T @ z.reshape(-1, z.shape[-1]))

    def join(values, axis):
        if not values:
            return None
        result = torch.cat(values, axis)
        return result if ctx.scale == 1.0 else result * ctx.scale

    return grad, join(dz, -1), join(dw, 0), None, None


_split_add.register_autograd(_split_grad, setup_context=_split_context)
flop_formula(_split_add)(_projection_flops)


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
        self.splits = (
            getattr(base, "lora_splits", None) if config.split_projections else None
        )
        if self.splits and (
            sum(self.splits) != self.out_features or min(self.splits) < 1
        ):
            raise ValueError("invalid output widths for split LoRA")
        options = {"device": base.weight.device, "dtype": config.factor_dtype}
        self.lora_a = nn.Parameter(
            torch.empty(
                config.rank * (len(self.splits) if self.splits else 1),
                self.in_features,
                **options,
            )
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
            if self.splits:
                return _split_add(base, inner, weight, scale, list(self.splits))
            return _projection_add(base, inner, weight, scale)
        if self.splits:
            return base + scale * torch.cat(
                [
                    F.linear(z, w)
                    for z, w in zip(
                        inner.chunk(len(self.splits), -1),
                        weight.split(self.splits, 0),
                        strict=True,
                    )
                ],
                -1,
            )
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


@torch.library.custom_op("mlops::lora_projection_add_into", mutates_args=("out",))
def _projection_add_into(
    out: torch.Tensor,
    base: torch.Tensor,
    inner: torch.Tensor,
    weight: torch.Tensor,
    scale: float,
) -> None:
    _add_into(out, base, inner, weight, scale)


@torch.library.custom_op("mlops::lora_split_projection_add_into", mutates_args=("out",))
def _split_add_into(
    out: torch.Tensor,
    base: torch.Tensor,
    inner: torch.Tensor,
    weight: torch.Tensor,
    scale: float,
    parts: list[int],
) -> None:
    _add_into(out, base, inner, weight, scale, parts)


def _add_into(out, base, inner, weight, scale, parts=None):
    from ..kernels.destinations import check_output
    from ..kernels.lora_linear import projection_add

    check_output(out, base, inner, weight)
    projection_add(base, inner, weight, scale, parts, out=out)


@_projection_add_into.register_fake
@_split_add_into.register_fake
def _into_fake(out, *args):
    return None


@flop_formula(_projection_add_into, _split_add_into)
def _into_flops(out, *args, **kwargs):
    return _projection_flops(*args, **kwargs)
