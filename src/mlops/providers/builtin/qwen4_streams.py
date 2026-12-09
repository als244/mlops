"""Qwen4 feature-gated stream reduction and scalar-gated residual injection."""

import torch

from ...dispatch.costs import flop_formula


@torch.library.custom_op("mlops::qwen4_stream_mix", mutates_args=())
def _mix(x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    from ...kernels.qwen4_streams import mix

    return mix(x, logits)


@_mix.register_fake
def _mix_fake(x, logits):
    return x.new_empty((*x.shape[:-2], x.shape[-1]))


@torch.library.custom_op("mlops::qwen4_stream_mix_bwd", mutates_args=())
def _mix_bwd(
    grad: torch.Tensor, x: torch.Tensor, logits: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    from ...kernels.qwen4_streams import mix

    return mix(x, logits, grad)


@_mix_bwd.register_fake
def _mix_bwd_fake(grad, x, logits):
    return x.new_empty(x.shape), logits.new_empty(logits.shape)


def _mix_ctx(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _mix_grad(ctx, grad):
    return _mix_bwd(grad, *ctx.saved_tensors)


_mix.register_autograd(_mix_grad, setup_context=_mix_ctx)


@torch.library.custom_op("mlops::qwen4_stream_inject", mutates_args=())
def _inject(
    residual: torch.Tensor, branch: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    from ...kernels.qwen4_streams import inject

    return inject(residual, branch, gate)


@_inject.register_fake
def _inject_fake(residual, branch, gate):
    return residual.new_empty(residual.shape)


@torch.library.custom_op("mlops::qwen4_stream_inject_bwd", mutates_args=())
def _inject_bwd(
    grad: torch.Tensor, branch: torch.Tensor, gate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    from ...kernels.qwen4_streams import inject

    return inject(None, branch, gate, grad)


@_inject_bwd.register_fake
def _inject_bwd_fake(grad, branch, gate):
    return branch.new_empty(branch.shape), gate.new_empty(gate.shape)


def _inject_ctx(ctx, inputs, output):
    ctx.save_for_backward(*inputs[1:])


def _inject_grad(ctx, grad):
    return grad, *_inject_bwd(grad, *ctx.saved_tensors)


_inject.register_autograd(_inject_grad, setup_context=_inject_ctx)


@flop_formula(_mix)
def _mix_flops(x, *args, **kwargs):
    return 6 * x.numel()


@flop_formula(_mix_bwd)
def _mix_bwd_flops(grad, x, *args, **kwargs):
    return 9 * x.numel()


@flop_formula(_inject, _inject_bwd)
def _inject_flops(streams, *args, **kwargs):
    return 2 * streams.numel()


def _cuda_streams(x):
    return (
        x.is_cuda
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and x.shape[-2] <= 16
        and x.shape[-1] <= 4096
    )


def qwen4_stream_mix(x, logits):
    """Mean of per-feature sigmoid-gated streams, shaped [..., groups, width]."""
    if x.shape != logits.shape or x.ndim < 2 or min(x.shape[-2:]) < 1:
        raise ValueError(
            "Qwen4 stream mix requires matching group and feature dimensions"
        )
    if _cuda_streams(x) and x.dtype == logits.dtype and x.device == logits.device:
        return _mix(x, logits)
    return (logits.sigmoid() * x).mean(-2)


def qwen4_stream_inject(residual, branch, gate):
    """Add one scaled copy of the branch to each residual stream."""
    if (
        residual.ndim < 2
        or min(residual.shape[-2:]) < 1
        or gate.shape != residual.shape[:-1]
        or branch.shape != (*residual.shape[:-2], residual.shape[-1])
    ):
        raise ValueError(
            "Qwen4 residual stream, branch and gate dimensions do not agree"
        )
    if (
        _cuda_streams(residual)
        and residual.dtype == branch.dtype == gate.dtype
        and residual.device == branch.device == gate.device
    ):
        return _inject(residual, branch, gate)
    return residual + branch.unsqueeze(-2) * gate.unsqueeze(-1)
