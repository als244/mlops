"""Package-owned deterministic embedding implementation."""

from __future__ import annotations

import torch

from ...dispatch import logical_costs as logical
from ...dispatch.context import weight_gradient_dtype
from ...dispatch.costs import flop_formula
from ...dispatch.registry import Implementation, SupportResult, register_implementation
from ...kernels.embedding import embedding_backward, embedding_backward_into
from ...kernels.row_sparse import is_row_sparse


def _supports(tokens, weight, *, surface, **_kwargs):
    del surface
    if not isinstance(tokens, torch.Tensor) or not isinstance(weight, torch.Tensor):
        return SupportResult.no("tokens and weight must be tensors")
    if weight.ndim != 2:
        return SupportResult.no("weight must have shape [vocabulary, width]")
    if tokens.device != weight.device:
        return SupportResult.no("tokens and weight must share a device")
    if tokens.dtype not in {torch.int32, torch.int64}:
        return SupportResult.no("tokens must use int32 or int64 indices")
    return SupportResult.yes()


def forward(tokens, weight):
    flat = torch.index_select(weight, 0, tokens.reshape(-1).long())
    return flat.reshape(*tokens.shape, weight.shape[1])


def backward(tokens, grad_output, num_embeddings, weight_grad_dtype=None):
    return embedding_backward(
        tokens, grad_output, int(num_embeddings), weight_grad_dtype
    )


# The forward takes the weight-gradient dtype too, so a captured forward
# records the one its backward will use.
@torch.library.custom_op(
    "mlops::embedding_builtin_deterministic_fwd",
    mutates_args=(),
)
def _forward_op(
    tokens: torch.Tensor,
    weight: torch.Tensor,
    weight_grad_dtype: torch.dtype | None,
) -> torch.Tensor:
    del weight_grad_dtype
    return forward(tokens, weight)


@_forward_op.register_fake
def _forward_fake(tokens, weight, weight_grad_dtype):
    del weight_grad_dtype
    return weight.new_empty((*tokens.shape, weight.shape[1]))


@torch.library.custom_op(
    "mlops::embedding_builtin_deterministic_bwd",
    mutates_args=(),
)
def _backward_op(
    tokens: torch.Tensor,
    grad_output: torch.Tensor,
    num_embeddings: int,
    weight_grad_dtype: torch.dtype | None,
) -> torch.Tensor:
    return backward(tokens, grad_output, int(num_embeddings), weight_grad_dtype)


@_backward_op.register_fake
def _backward_fake(tokens, grad_output, num_embeddings, weight_grad_dtype):
    del tokens
    return grad_output.new_empty(
        (num_embeddings, grad_output.shape[-1]),
        dtype=grad_output.dtype if weight_grad_dtype is None else weight_grad_dtype,
    )


@torch.library.custom_op(
    "mlops::embedding_builtin_deterministic_bwd_accumulate",
    mutates_args=("destinations",),
)
def _accumulate_op(
    tokens: torch.Tensor,
    grad_output: torch.Tensor,
    num_embeddings: int,
    weight_grad_dtype: torch.dtype | None,
    destinations: list[torch.Tensor],
    output_indices: list[int],
    contract_version: int,
) -> torch.Tensor:
    if contract_version != 1 or output_indices != [0] or len(destinations) != 1:
        raise ValueError("invalid embedding gradient destination contract")
    destination = destinations[0]
    shape = (num_embeddings, grad_output.shape[-1])
    sparse = is_row_sparse(destination, shape)
    if destination.shape != shape and not sparse:
        raise ValueError("embedding gradient destination shape mismatch")
    embedding_backward_into(tokens, grad_output, destination, sparse=sparse)
    if sparse and destination[-1, 0].view(torch.int32).item():
        raise RuntimeError(
            "row-sparse gradient capacity exhausted; increase sparse_gradient_rows"
        )
    return grad_output.new_empty(0)


@_accumulate_op.register_fake
def _accumulate_fake(
    tokens,
    grad_output,
    num_embeddings,
    weight_grad_dtype,
    destinations,
    output_indices,
    contract_version,
):
    return grad_output.new_empty(0)


@flop_formula(_accumulate_op)
def _accumulate_flops(tokens, grad_output, num_embeddings, *_args, **kwargs):
    return _backward_flops(tokens, grad_output, num_embeddings)


@flop_formula(_forward_op)
def _forward_flops(tokens, weight, *_rest, out_val=None, **_kwargs):
    del out_val
    return logical.embedding(tokens, weight, entrypoint="forward").logical_flops


@flop_formula(_backward_op)
def _backward_flops(
    tokens, grad_output, num_embeddings, *_rest, out_val=None, **_kwargs
):
    del out_val
    # The table's shape is all the estimate needs, so stand in for it on meta.
    table = torch.empty(
        (int(num_embeddings), grad_output.shape[-1]),
        dtype=grad_output.dtype,
        device="meta",
    )
    return logical.embedding(tokens, table, entrypoint="backward").logical_flops


def _setup_context(ctx, inputs, output):
    tokens, weight, weight_grad_dtype = inputs
    ctx.save_for_backward(tokens)
    ctx.num_embeddings = weight.shape[0]
    ctx.weight_grad_dtype = weight_grad_dtype


def _autograd_backward(ctx, grad_output):
    (tokens,) = ctx.saved_tensors
    grad_weight = _backward_op(
        tokens, grad_output, ctx.num_embeddings, ctx.weight_grad_dtype
    )
    return None, grad_weight, None


_forward_op.register_autograd(_autograd_backward, setup_context=_setup_context)


def apply(tokens, weight):
    return _forward_op(tokens, weight, weight_gradient_dtype())


IMPLEMENTATION = register_implementation(
    Implementation(
        operation="embedding",
        implementation_id="builtin.embedding.deterministic",
        provider="builtin",
        priority=100,
        deterministic=True,
        supports=_supports,
        apply=apply,
        forward=forward,
        backward=backward,
    )
)

__all__ = ["IMPLEMENTATION", "apply", "backward", "forward"]


@torch.library.custom_op("mlops::scaled_fp8_embedding", mutates_args=())
def scaled_fp8_embedding(
    tokens: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Gather a frozen E4M3 table and apply a shared dequantization scale."""
    if tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("embedding indices must be int32 or int64")
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn or scale.numel() != 1:
        raise ValueError("expected an E4M3 table and a single scale")
    if not weight.is_contiguous() or not scale.is_floating_point():
        raise ValueError("expected contiguous embedding rows and a floating scale")
    if not tokens.is_cuda:
        raw = (
            weight.view(torch.uint8)
            .index_select(0, tokens.reshape(-1))
            .view(weight.dtype)
        )
        return (raw.to(scale.dtype) * scale.reshape(())).reshape(
            *tokens.shape, weight.shape[1]
        )
    import triton

    from ...kernels.scaled_embedding import _scaled_fp8_embedding

    out = scale.new_empty((*tokens.shape, weight.shape[1]), device=tokens.device)
    if out.numel():
        _scaled_fp8_embedding[(triton.cdiv(out.numel(), 256),)](
            tokens.contiguous(),
            weight.view(torch.uint8),
            scale,
            out,
            tokens.numel(),
            weight.shape[0],
            weight.shape[1],
            torch.cuda.get_device_capability(tokens.device) >= (8, 9),
            256,
        )
    return out


@scaled_fp8_embedding.register_fake
def _scaled_fake(tokens, weight, scale):
    return tokens.new_empty((*tokens.shape, weight.shape[1]), dtype=scale.dtype)


@flop_formula(scaled_fp8_embedding)
def _scaled_embedding_flops(tokens, weight, scale, *, out_val=None):
    return tokens.numel() * weight.shape[1]
