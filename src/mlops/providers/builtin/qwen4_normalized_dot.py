"""Qwen4 Engram dot product between separately normalized features."""

import torch

from ...dispatch.context import weight_gradient_dtype
from ...dispatch.costs import flop_formula
from .grouped_rms_norm import grouped_rms_norm


@torch.library.custom_op("mlops::qwen4_normalized_dot", mutates_args=())
def _dot(
    k: torch.Tensor,
    q: torch.Tensor,
    wk: torch.Tensor,
    wq: torch.Tensor,
    eps: float,
    grad_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from ...kernels.qwen4_normalized_dot import affinity

    return affinity(k, q, wk, wq, eps)


@_dot.register_fake
def _dot_fake(k, q, wk, wq, eps, grad_dtype):
    return (
        k.new_empty(k.shape[:-1]),
        k.new_empty(k.shape[:-1], dtype=torch.float32),
        q.new_empty(q.shape[:-1], dtype=torch.float32),
    )


@torch.library.custom_op("mlops::qwen4_normalized_dot_bwd", mutates_args=())
def _bwd(
    grad: torch.Tensor,
    k: torch.Tensor,
    q: torch.Tensor,
    wk: torch.Tensor,
    wq: torch.Tensor,
    rk: torch.Tensor,
    rq: torch.Tensor,
    need_wk: bool,
    need_wq: bool,
    grad_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from ...kernels.qwen4_normalized_dot import affinity

    return affinity(
        k,
        q,
        wk,
        wq,
        0.0,
        grad=grad,
        stats=(rk, rq),
        need_gains=(need_wk, need_wq),
        grad_dtype=grad_dtype,
    )


@_bwd.register_fake
def _bwd_fake(grad, k, q, wk, wq, rk, rq, need_wk, need_wq, grad_dtype):
    return (
        k.new_empty(k.shape),
        q.new_empty(q.shape),
        wk.new_empty(wk.shape if need_wk else (0,), dtype=grad_dtype or wk.dtype),
        wq.new_empty(wq.shape if need_wq else (0,), dtype=grad_dtype or wq.dtype),
    )


def _setup(ctx, inputs, output):
    k, q, wk, wq, _, ctx.grad_dtype = inputs
    ctx.save_for_backward(k, q, wk, wq, *output[1:])
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(*output[1:])


def _grad(ctx, grad, *_):
    need_wk, need_wq = ctx.needs_input_grad[2:4]
    dk, dq, dwk, dwq = _bwd(grad, *ctx.saved_tensors, need_wk, need_wq, ctx.grad_dtype)
    return dk, dq, dwk if need_wk else None, dwq if need_wq else None, None, None


_dot.register_autograd(_grad, setup_context=_setup)


@flop_formula(_dot)
def _fwd_flops(k, *args, **kwargs):
    return 12 * k.numel() + 6 * k.numel() // k.shape[-1]


@flop_formula(_bwd)
def _bwd_flops(grad, k, *args, **kwargs):
    return 26 * k.numel() + 2 * grad.numel()


def normalized_dot(k, q, wk, wq, eps):
    """Return per-stream feature dot products after two zero-centered RMS normalizations."""
    if (
        k.shape != q.shape
        or k.ndim < 2
        or wk.ndim != 2
        or k.shape[-2:] != wk.shape
        or wq.shape != wk.shape
        or min(wk.shape) < 1
        or k.dtype != q.dtype
        or not k.is_floating_point()
        or not all(w.is_floating_point() for w in (wk, wq))
        or any(x.device != k.device for x in (q, wk, wq))
    ):
        raise ValueError("invalid normalized feature dot geometry or precision")
    supported = (torch.float32, torch.float16, torch.bfloat16)
    if (
        k.is_cuda
        and all(x.dtype in supported for x in (k, wk, wq))
        and k.shape[-1] <= 16384
    ):
        return _dot(k, q, wk, wq, eps, weight_gradient_dtype())[0]
    k_norm = grouped_rms_norm(k, wk, eps, zero_centered=True)
    q_norm = grouped_rms_norm(q, wq, eps, zero_centered=True)
    return (k_norm * q_norm).sum(-1)
