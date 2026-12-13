"""Last-dimension L2 normalization used by linear attention."""

from __future__ import annotations

import torch


def l2_norm_forward(x, eps):
    x_float = x.float()
    rstd = torch.rsqrt(x_float.square().sum(-1) + float(eps))
    return (x_float * rstd.unsqueeze(-1)).to(x.dtype), rstd


def fla_l2_norm_forward(x, eps):
    from fla.modules.l2norm import l2norm_fwd

    if not x.is_contiguous() and 0 < x.shape[-1] <= 512:
        from .hybrid_layout import strided_l2_forward

        return strided_l2_forward(x, eps)
    return l2norm_fwd(x.contiguous(), float(eps))


def fla_l2_norm_backward(grad_output, output, rstd, eps):
    from fla.modules.l2norm import l2norm_bwd

    return l2norm_bwd(output, rstd, grad_output.contiguous(), float(eps))


def fla_l2_norm_into(out, x, eps):
    """Use the same strided and FLA 0.5.2 kernels with caller-owned output."""
    import triton
    from fla.modules.l2norm import l2norm_fwd_kernel, l2norm_fwd_kernel1

    width = x.shape[-1]
    if not x.is_contiguous() and 0 < width <= 512:
        from .hybrid_layout import strided_l2_forward

        return strided_l2_forward(x, eps, output=out)[1]
    if width <= 0 or width * x.element_size() > 65536:
        raise ValueError("unsupported feature size for FLA L2 normalization")
    rows = x.numel() // width
    rstd = x.new_empty(x.shape[:-1], dtype=torch.float32)
    if not rows:
        return rstd
    args = {
        "x": x.contiguous(),
        "y": out,
        "rstd": rstd,
        "eps": float(eps),
        "D": width,
        "BD": triton.next_power_of_2(width),
    }
    if width <= 512:

        def grid(meta):
            return (triton.cdiv(rows, meta["BT"]),)

        l2norm_fwd_kernel[grid](**args, T=rows, NB=triton.cdiv(rows, 2048 * 32))
    else:
        l2norm_fwd_kernel1[(rows,)](**args)
    return rstd
