"""Low-rank GEMM with the dense base projection in its epilogue."""

import triton
import triton.language as tl


@triton.jit
def mlops_lora_projection_add(
    BASE,
    INNER,
    WEIGHT,
    OUT,
    rows,
    WIDTH: tl.constexpr,
    RANK: tl.constexpr,
    SCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    a = tl.load(
        INNER + row[:, None] * RANK + k[None, :],
        (row[:, None] < rows) & (k[None, :] < RANK),
        0,
    )
    b = tl.load(
        WEIGHT + col[:, None] * RANK + k[None, :],
        (col[:, None] < WIDTH) & (k[None, :] < RANK),
        0,
    )
    offset = row[:, None] * WIDTH + col[None, :]
    mask = (row[:, None] < rows) & (col[None, :] < WIDTH)
    dtype: tl.constexpr = BASE.dtype.element_ty
    base = tl.load(BASE + offset, mask, 0).to(tl.float32)
    # Match the low-precision linear and scale before the residual addition.
    delta = tl.dot(a, tl.trans(b)).to(dtype).to(tl.float32)
    if SCALE != 1.0:
        delta = (delta * SCALE).to(dtype).to(tl.float32)
    tl.store(OUT + offset, base + delta, mask)


def projection_add(base, inner, weight, scale):
    import torch

    width, rank = weight.shape
    if (
        base.shape != (*inner.shape[:-1], width)
        or inner.shape[-1] != rank
        or rank < 1
        or rank > 32
        or base.dtype not in (torch.float16, torch.bfloat16)
        or base.dtype != inner.dtype
        or base.dtype != weight.dtype
        or base.device != inner.device
        or base.device != weight.device
    ):
        raise ValueError("incompatible low-rank projection and base tensors")
    # CUDA grid Y admits at most 65,535 output-feature tiles.
    if triton.cdiv(width, 128) > 65535 or not (
        base.is_contiguous() and inner.is_contiguous() and weight.is_contiguous()
    ):
        delta = torch.nn.functional.linear(inner, weight)
        return (base + (delta if scale == 1.0 else delta * scale)).contiguous()
    rows = inner.numel() // rank
    out = base.new_empty(base.shape)
    if rows and width:
        mlops_lora_projection_add[(triton.cdiv(rows, 32), triton.cdiv(width, 128))](
            base,
            inner,
            weight,
            out,
            rows,
            width,
            rank,
            scale,
            32,
            128,
            max(16, triton.next_power_of_2(rank)),
        )
    return out
