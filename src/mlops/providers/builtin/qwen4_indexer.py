"""Qwen4 packed key compression for the sparse block indexer."""

import torch
from torch.nn import functional as F

from ...dispatch.costs import flop_formula


@torch.library.custom_op("mlops::qwen4_compress_keys", mutates_args=())
def _compress(
    keys: torch.Tensor, positions: torch.Tensor, ratio: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from ...kernels.selected_attention import compress_packed_keys

    return compress_packed_keys(keys, positions, ratio)


@_compress.register_fake
def _fake(keys, positions, ratio):
    batch, length, width = keys.shape
    groups = (length + ratio - 1) // ratio
    return (
        keys.new_empty((batch, groups, width)),
        positions.new_empty((batch, groups), dtype=torch.int64),
        positions.new_empty((batch, groups)),
    )


@flop_formula(_compress)
def _flops(keys, positions, ratio, **kwargs):
    return keys.numel()


def qwen4_compress_keys(keys, positions, ratio):
    """Return mean keys, complete physical block ends and the starting rotary positions."""
    if (
        keys.ndim != 3
        or positions.shape != keys.shape[:2]
        or ratio < 1
        or keys.device != positions.device
        or not keys.is_floating_point()
        or positions.dtype not in (torch.int32, torch.int64)
        or keys.shape[-1] < 1
    ):
        raise ValueError("invalid Qwen4 packed compression geometry")
    if (
        keys.is_cuda
        and ratio <= 32
        and keys.shape[-1] <= 512
        and keys.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and not (torch.is_grad_enabled() and keys.requires_grad)
    ):
        return _compress(keys, positions, ratio)
    batch, length, _ = keys.shape
    if length == 0:
        return keys[:, :0], positions.long(), positions
    token = torch.arange(length, device=keys.device)
    ends = torch.where((positions + 1) % ratio == 0, token, -1)
    ends = (
        F.pad(ends, (0, -length % ratio), value=-1).unflatten(-1, (-1, ratio)).amax(-1)
    )
    starts = (ends - ratio + 1).clamp_min(0)
    rows = (starts.unsqueeze(-1) + torch.arange(ratio, device=keys.device)).clamp_max(
        length - 1
    )
    pooled = (
        keys[torch.arange(batch, device=keys.device)[:, None, None], rows]
        .float()
        .mean(2)
    )
    return pooled.to(keys.dtype), ends, positions.gather(1, starts)
