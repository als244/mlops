"""Custom operation for refreshing block-scaled compute weights from a master."""

import torch

from ...dispatch.costs import flop_formula
from ...kernels.block_fp8 import quantize_blocks


@torch.library.custom_op("mlops::requantize_block_fp8", mutates_args=())
def requantize_block_fp8(master: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a floating master [..., M, N] as E4M3 plus FP32 128x128 scales.

    Each call derives fresh scales from the current master. Incomplete edge
    blocks use their valid entries. Leading dimensions enumerate independent
    matrices. Both outputs are detached compute-weight storage.
    """
    return quantize_blocks(master)


@requantize_block_fp8.register_fake
def _requantize_fake(master):
    if master.ndim < 2 or master.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("block FP8 requires floating matrices of rank two or greater")
    m, n = master.shape[-2:]
    return (
        master.new_empty(master.shape, dtype=torch.float8_e4m3fn),
        master.new_empty(
            (*master.shape[:-2], -(-m // 128), -(-n // 128)), dtype=torch.float32
        ),
    )


def _storage_only(ctx, inputs, output):
    ctx.mark_non_differentiable(*output)


requantize_block_fp8.register_autograd(
    lambda ctx, *grad: None, setup_context=_storage_only
)


@flop_formula(requantize_block_fp8)
def _requantize_flops(master, *, out_val=None):
    # Magnitude, maximum reduction and normalization per value, plus a scale per block.
    return 3 * master.numel() + out_val[1].numel()
