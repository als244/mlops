"""Deterministic embedding-gradient accumulation."""

from __future__ import annotations

import torch

from .addresses import launch_addressable

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:
    from .row_sparse import claim_row

    @triton.jit
    def _segment_kernel(
        sorted_tokens_ptr,
        order_ptr,
        grad_output_ptr,
        grad_weight_ptr,
        token_count,
        width,
        grad_stride,
        weight_stride,
        SPARSE_SLOTS: tl.constexpr,
        ACCUMULATE: tl.constexpr,
        SEARCH_ITERS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        index = tl.program_id(0)
        token = tl.load(sorted_tokens_ptr + index)
        previous = tl.load(sorted_tokens_ptr + index - 1, mask=index > 0, other=-1)
        if index > 0 and previous == token:
            return

        low = index
        high = token_count
        for _ in range(SEARCH_ITERS):
            middle = (low + high) // 2
            value = tl.load(sorted_tokens_ptr + tl.minimum(middle, token_count - 1))
            ended = (middle >= token_count) | (value != token)
            high = tl.where(ended, middle, high)
            low = tl.where(ended, low, middle)
        segment_length = high - index

        if SPARSE_SLOTS:
            slot = claim_row(grad_weight_ptr, token, width, SPARSE_SLOTS)
            if slot < 0:
                return
            destination_row = grad_weight_ptr + slot * weight_stride + 1
        else:
            destination_row = grad_weight_ptr + token.to(tl.int64) * weight_stride
        for offset in range(0, width, BLOCK):
            columns = offset + tl.arange(0, BLOCK)
            mask = columns < width
            accumulator = tl.zeros((BLOCK,), tl.float32)
            for segment_index in range(segment_length):
                source = tl.load(order_ptr + index + segment_index)
                accumulator += tl.load(
                    grad_output_ptr + source * grad_stride + columns,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
            address = destination_row + columns
            if ACCUMULATE:
                accumulator += tl.load(address, mask=mask, other=0).to(tl.float32)
            tl.store(
                address,
                accumulator.to(grad_weight_ptr.dtype.element_ty),
                mask=mask,
            )


def embedding_backward(
    tokens: torch.Tensor,
    grad_output: torch.Tensor,
    num_embeddings: int,
    grad_weight_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Produce a deterministic dense embedding-table gradient, summed at fp32
    and returned at ``grad_weight_dtype`` -- ``grad_output``'s when ``None``."""
    grad_weight = torch.zeros(
        (int(num_embeddings), grad_output.shape[-1]),
        dtype=grad_output.dtype if grad_weight_dtype is None else grad_weight_dtype,
        device=grad_output.device,
    )
    embedding_backward_into(tokens, grad_output, grad_weight, accumulate=False)
    return grad_weight


def embedding_backward_into(
    tokens, grad_output, destination, *, accumulate=True, sparse=False
):
    """Sum repeated token gradients in a caller-owned contiguous table."""
    flat_tokens = tokens.reshape(-1)
    width = grad_output.shape[-1]
    flat_grad = grad_output.reshape(flat_tokens.numel(), width).contiguous()
    if not destination.is_contiguous() or destination.shape[1] != width + int(sparse):
        raise ValueError("embedding gradient destination must be a contiguous table")
    if not flat_tokens.numel():
        return
    if triton is not None and grad_output.is_cuda:
        order = torch.argsort(flat_tokens.long(), stable=True)
        sorted_tokens = flat_tokens.long()[order].contiguous()
        iterations = max(1, (flat_tokens.numel() - 1).bit_length() + 1)
        launch_addressable(
            _segment_kernel,
            (flat_tokens.numel(),),
            sorted_tokens,
            order,
            flat_grad,
            destination,
            flat_tokens.numel(),
            flat_grad.shape[1],
            flat_grad.stride(0),
            destination.stride(0),
            SPARSE_SLOTS=destination.shape[0] - 1 if sparse else 0,
            ACCUMULATE=accumulate,
            SEARCH_ITERS=iterations,
            BLOCK=1024,
            num_warps=4,
            num_stages=2,
        )
        return

    # Reduce only the selected rows in fp32, then round once per destination.
    rows, inverse = torch.unique(flat_tokens.long(), sorted=True, return_inverse=True)
    updates = torch.zeros(
        (rows.numel(), width), dtype=torch.float32, device=destination.device
    )
    updates.index_add_(0, inverse, flat_grad.float())
    if sparse:
        keys = destination.view(torch.int32)[:, 0]
        slots = destination.shape[0] - 1
        for row, update in zip(rows.tolist(), updates, strict=True):
            slot = ((row * 2654435761) & 0xFFFFFFFF) % slots
            for _ in range(slots):
                if keys[slot].item() in (0, row + 1):
                    if keys[slot].item() == 0:
                        count = destination.view(torch.int32)[-1, 1]
                        count.add_(1)
                        if count.item() > slots // 2:
                            keys[-1] = 1
                            return
                    keys[slot] = row + 1
                    destination[slot, 1:].add_(update)
                    break
                slot = (slot + 1) % slots
            else:
                keys[-1] = 1
        return
    if accumulate:
        updates += destination.index_select(0, rows).float()
    destination.index_copy_(0, rows, updates.to(destination.dtype))
