"""Fused gain and L2 clipping for 128-wide attention heads on SM120."""

import torch
import triton
import triton.language as tl


@triton.jit
def _clip_head_rows(
    X,
    Gain,
    Out,
    Norm,
    rows,
    H: tl.constexpr,
    LIMIT: tl.constexpr,
    EPS: tl.constexpr,
    BR: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    feature = tl.arange(0, 128)
    offset = row[:, None] * 128 + feature[None, :]
    live = row[:, None] < rows
    value = tl.load(X + offset, live, other=0).to(tl.float32)
    if Gain is not None:
        head = row % H
        value *= tl.load(Gain + head[:, None] * 128 + feature[None, :]).to(tl.float32)

    # ATen's contiguous FP32 norm loads four adjacent features per lane,
    # then sums the 32 lanes in descending shuffle offsets. Its order affects
    # BF16 midpoint rounding before the checkpoint's expert quantizer.
    even, odd = tl.split(tl.reshape(value * value, (BR, 32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    total = ((a + b) + c) + d
    for level in tl.static_range(5):
        halves = tl.reshape(total, (BR, 2, 16 >> level))
        left, right = tl.split(tl.permute(halves, (0, 2, 1)))
        total = left + right
    length = tl.sqrt_rn(tl.reshape(total, (BR,)))
    raw = LIMIT * tl.div_rn(1.0, length + EPS)
    scale = tl.where(raw > 1.0, 1.0, raw)
    tl.store(Out + offset, value * scale[:, None], live)
    tl.store(Norm + row, length, row < rows)


def clip_head_rows(x, gain, limit, eps):
    out = torch.empty_like(x)
    norm = x.new_empty((*x.shape[:-1], 1), dtype=torch.float32)
    rows = x.numel() // 128
    _clip_head_rows[(triton.cdiv(rows, 16),)](
        x,
        gain,
        out,
        norm,
        rows,
        x.shape[-2],
        limit,
        eps,
        16,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out, norm
