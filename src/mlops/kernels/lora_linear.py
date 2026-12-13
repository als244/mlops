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
    PARTS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    # A packed projection may have independent low-rank subspaces. Each
    # output tile is inside a single part (checked before launch).
    branch = 0
    end = 0
    for i in tl.static_range(len(PARTS) - 1):
        end += PARTS[i]
        branch += (tl.program_id(1) * BN >= end).to(tl.int32)
    a = tl.load(
        INNER + row[:, None] * (len(PARTS) * RANK) + branch * RANK + k[None, :],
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


def projection_add(base, inner, weight, scale, parts=None, *, out=None):
    import torch

    width, rank = weight.shape
    parts = tuple(parts or (width,))
    if (
        base.shape != (*inner.shape[:-1], width)
        or inner.shape[-1] != rank * len(parts)
        or sum(parts) != width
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
    if (
        triton.cdiv(width, 128) > 65535
        or any(n % 128 for n in parts[:-1])
        or not (
            base.is_contiguous() and inner.is_contiguous() and weight.is_contiguous()
        )
    ):
        delta = torch.cat(
            [
                torch.nn.functional.linear(z, w)
                for z, w in zip(
                    inner.split(rank, -1), weight.split(parts, 0), strict=True
                )
            ],
            -1,
        )
        update = delta if scale == 1.0 else delta * scale
        if out is not None:
            return torch.add(base, update, out=out)
        return (base + update).contiguous()
    rows = inner.numel() // inner.shape[-1]
    if out is None:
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
            parts,
        )
    return out
