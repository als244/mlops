"""Dispatcher-contract checks for every opaque training operation."""

import ast
import importlib
from functools import partial
from pathlib import Path

import pytest
import torch

import mlops
from mlops.attention_residual import attention_residual, attention_residual_streams
from mlops.lora import grouped as lora_grouped
from mlops.lora import linear as lora_linear
from mlops.lora import shared_outer as lora_shared_outer
from mlops.preparation.packed_sequence import _prepare_op
from mlops.projected_relative_attention import projected_relative_gqa
from mlops.providers import routed_rows
from mlops.providers.builtin import (
    dynamic_residual_conv,
    grouped_rms_norm,
    groupwise_experts,
    inkling_activation,
    message_gate,
    microscaled_experts,
    qwen4_engram,
    qwen4_indexer,
    qwen4_normalized_dot,
    qwen4_streams,
)
from mlops.providers.builtin import (
    sigmoid_routing as routing,
)
from mlops.providers.builtin.adamw import (
    _functional_op,
    _in_place_op,
    _master_functional_op,
    _master_in_place_op,
    _master_out_op,
    _out_op,
)
from mlops.providers.builtin.fused_adamw import fused_adamw_
from mlops.providers.builtin.l2_clip import _clip_vector_norm, l2_clip_scale
from mlops.relative_attention import relative_gqa_fused, relative_gqa_query_blocks

# Import the defining modules without reaching through their public function
# aliases. The model-facing package intentionally exports only semantic calls.


fla_hybrid = importlib.import_module("mlops.providers.fla.hybrid")
fla_split_conv = importlib.import_module("mlops.providers.fla.causal_conv_qkv")
dsa = importlib.import_module("mlops.providers.builtin.dsa")
cross_entropy = importlib.import_module("mlops.providers.builtin.cross_entropy")
selected_attention = importlib.import_module(
    "mlops.providers.builtin.selected_attention"
)
embedding = importlib.import_module("mlops.providers.builtin.embedding")
flash_attention = importlib.import_module("mlops.providers.builtin.flash_attention")
gelu = importlib.import_module("mlops.providers.builtin.gelu")
head = importlib.import_module("mlops.providers.builtin.head")
head_objective = importlib.import_module("mlops.providers.builtin.head_objective")
lora_head = importlib.import_module("mlops.providers.builtin.lora_head")
layer_norm = importlib.import_module("mlops.providers.builtin.layer_norm")
moe = importlib.import_module("mlops.providers.builtin.moe")
moe_composed = importlib.import_module("mlops.providers.builtin.moe_composed")
partial_rope = importlib.import_module("mlops.providers.builtin.partial_rope")
rms_norm = importlib.import_module("mlops.providers.builtin.rms_transforms")
rms_norm_builtin = importlib.import_module("mlops.providers.builtin.rms_norm")
sonicmoe_moe = importlib.import_module("mlops.providers.sonicmoe.moe")
sonicmoe_moe_composed = importlib.import_module("mlops.providers.sonicmoe.moe_composed")
sonicmoe_lora = importlib.import_module("mlops.providers.sonicmoe.lora")
sonicmoe_lora_destinations = importlib.import_module(
    "mlops.providers.sonicmoe.lora_destinations"
)
rope = importlib.import_module("mlops.providers.builtin.rope")
swiglu = importlib.import_module("mlops.providers.builtin.swiglu")


PACKAGE_ROOT = Path(mlops.__file__).resolve().parent


kda = importlib.import_module("mlops.providers.fla.kda")
sparse_latent = importlib.import_module("mlops.providers.builtin.sparse_latent")
sparse_latent_rope = importlib.import_module(
    "mlops.providers.builtin.sparse_latent_rope"
)
sparse_latent_hopper = importlib.import_module(
    "mlops.providers.builtin.sparse_latent_hopper"
)
pooled_indexer = importlib.import_module("mlops.providers.builtin.pooled_indexer")

cula_kda = importlib.import_module("mlops.providers.cula.kda")
cula_kda_native = importlib.import_module("mlops.providers.cula.kda_native")
cudnn_indexer = importlib.import_module("mlops.providers.cudnn.pooled_indexer")
mhc_builtin = importlib.import_module("mlops.providers.builtin.hyper_connection")
mhc_tilekernels = importlib.import_module(
    "mlops.providers.tilekernels.hyper_connection"
)
mhc_deepgemm = importlib.import_module("mlops.providers.deepgemm.hyper_connection")

FORWARD_OPERATORS = {
    "scaled_fp8_embedding": embedding.scaled_fp8_embedding,
    "block_fp8_grouped_projection": importlib.import_module(
        "mlops.lora.block_projection"
    )._product,
    "dynamic_residual_conv": dynamic_residual_conv.dynamic_residual_conv,
    "normalized_message_gate": message_gate._gate,
    "packed_residual_conv": inkling_activation.packed_residual_conv,
    "relative_gqa_fused": relative_gqa_fused,
    "projected_relative_gqa": projected_relative_gqa,
    "sigmoid_gated_value": inkling_activation.sigmoid_gated_value,
    "residual_tap_mix": inkling_activation.residual_tap_mix,
    "routed_softcapped_swiglu": inkling_activation.routed_softcapped_swiglu,
    "relative_gqa_query_blocks": relative_gqa_query_blocks,
    "l2_clip_scale": l2_clip_scale,
    "clip_vector_norm": _clip_vector_norm,
    "attention_residual": attention_residual,
    "attention_residual_streams": attention_residual_streams,
    "rms_normalize_fp32": rms_norm.rms_normalize_fp32,
    "rms_gain_cast": rms_norm._gain_cast,
    "rms_concat": rms_norm._rms_concat,
    "stable_normalized_sigmoid_topk": routing._stable_normalized,
    "groupwise_expert_linear": groupwise_experts._product,
    "microscaled_expert_linear": groupwise_experts._native,
    "routed_microscaled_expert_linear": microscaled_experts._routed,
    "routed_microscaled_lora_up": microscaled_experts._lora_up,
    "block_scaled_mxfp8_expert_linear": microscaled_experts._scaled,
    "kimi_delta_attention_cula_sm90_fwd": cula_kda._forward,
    "kimi_delta_attention_cula_sm90_native_fwd": cula_kda_native._forward,
    "pooled_topk_cudnn_sm90": cudnn_indexer._select,
    "mhc_mix_four": mhc_builtin.mix,
    "mhc_post_four": mhc_builtin._post,
    "mhc_sinkhorn_tilekernels": mhc_tilekernels._sinkhorn,
    "mhc_post_tilekernels": mhc_tilekernels._post,
    "mhc_pre_deepgemm": mhc_deepgemm._forward,
    "kimi_delta_attention_fla_fwd": kda._forward,
    "kimi_delta_attention_fla_ieee_fwd": kda._forward_ieee,
    "sparse_latent_attention_tilelang_fwd": sparse_latent._forward,
    "sparse_latent_rope_tilelang_fwd": sparse_latent_rope._forward,
    "sparse_latent_attention_hopper_fwd": sparse_latent_hopper._forward,
    "sparse_latent_rope_hopper_fwd": sparse_latent_hopper._rope_forward,
    "pooled_topk_builtin_triton": pooled_indexer._select,
    "lora_grouped_linear_fwd": lora_grouped._forward,
    "lora_projection_add": lora_linear._projection_add,
    "lora_split_projection_add": lora_linear._split_add,
    "lora_shared_gate_up": lora_shared_outer._gate_up,
    "lora_sonicmoe_up_fwd": sonicmoe_lora._up_forward,
    "lora_sonicmoe_down_fwd": sonicmoe_lora._down_forward,
    "lora_route": routed_rows._route,
    "lora_router_logits": routed_rows._router_logits,
    "lora_dispatch": routed_rows._dispatch,
    "lora_combine": routed_rows._combine,
    "lora_sum_rows": routed_rows.sum_rows,
    "causal_conv_silu_fla_fwd": fla_hybrid._causal_forward_op,
    "causal_conv_silu_qkv_fla_fwd": fla_split_conv._forward,
    "cross_entropy_builtin_triton_fwd": cross_entropy._forward_op,
    "grouped_rms_norm_fwd": grouped_rms_norm._forward,
    "qwen4_stream_mix": qwen4_streams._mix,
    "qwen4_stream_inject": qwen4_streams._inject,
    "qwen4_normalized_dot": qwen4_normalized_dot._dot,
    "qwen4_ple_conv_fwd": qwen4_engram._conv,
    "selected_block_gqa_fwd": selected_attention._fwd,
    "dsa_attention_builtin_sparse_fwd": dsa._attention_forward_op,
    "embedding_builtin_deterministic_fwd": embedding._forward_op,
    "flash_attention_builtin_aten_fwd": flash_attention._forward_op,
    "gated_rms_norm_fla_fwd": fla_hybrid._gated_forward_op,
    "gelu_builtin_aten_explicit_backward_fwd": gelu._forward_op,
    "head_loss_builtin_chunked_fwd": head._forward_op,
    "head_objective_builtin_chunked_fwd": head_objective._forward_op,
    "lora_head_loss_builtin_chunked_fwd": lora_head._forward_op,
    "l2_norm_fla_fwd": fla_hybrid._l2_forward_op,
    "layer_norm_builtin_triton_fwd": layer_norm._forward_op,
    "linear_attention_fla_gated_delta_rule_fwd": fla_hybrid._linear_forward_op,
    "moe_builtin_grouped_gemm_fwd": moe._forward_op,
    "moe_builtin_grouped_gemm_prepare_fwd": moe_composed._prepare_op,
    "moe_builtin_grouped_gemm_finish_fwd": moe_composed._finish_op,
    "moe_sonicmoe_fwd": sonicmoe_moe._forward_op,
    "sonicmoe_up_fwd": sonicmoe_moe_composed.up.project,
    "moe_sonicmoe_prepare_fwd": sonicmoe_moe_composed._prepare_op,
    "moe_sonicmoe_prepare_activated_fwd": sonicmoe_moe_composed._prepare_activated_op,
    "moe_sonicmoe_finish_fwd": sonicmoe_moe_composed._finish_op,
    "partial_rope_builtin_triton_fwd": partial_rope._forward_op,
    "rms_norm_builtin_triton_fwd": rms_norm_builtin._forward_op,
    "rope_builtin_triton_table_fwd": rope._table_forward_op,
    "rope_builtin_triton_analytic_fwd": rope._analytic_forward_op,
    "packed_swiglu_builtin_triton_fwd": swiglu._packed_forward_op,
    "packed_swiglu_builtin_triton_legacy_fwd": swiglu._packed_legacy_forward_op,
    "swiglu_builtin_triton_fwd": swiglu._forward_op,
    "swiglu_builtin_triton_legacy_fwd": swiglu._legacy_forward_op,
}

BACKWARD_OPERATORS = {
    "grouped_rms_norm_bwd",
    "qwen4_stream_mix_bwd",
    "qwen4_stream_inject_bwd",
    "qwen4_normalized_dot_bwd",
    "qwen4_ple_conv_bwd",
    "selected_block_gqa_bwd",
    "selected_block_gqa_grouped_bwd",
    "dynamic_residual_conv_backward",
    "message_gate_backward_rows",
    "packed_residual_conv_dx",
    "attention_residual_backward",
    "attention_residual_streams_backward",
    "relative_gqa_fused_backward",
    "projected_relative_gqa_backward",
    "routed_softcapped_swiglu_backward",
    "relative_gqa_query_blocks_backward",
    "microscaled_expert_dgrad",
    "kimi_delta_attention_cula_sm90_bwd",
    "kimi_delta_attention_cula_sm90_native_bwd",
    "mhc_post_four_input_grads",
    "mhc_post_four_coefficient_grads",
    "mhc_sinkhorn_tilekernels_backward",
    "mhc_post_tilekernels_backward",
    "mhc_pre_deepgemm_backward",
    "kimi_delta_attention_fla_bwd",
    "kimi_delta_attention_fla_ieee_bwd",
    "sparse_latent_attention_tilelang_bwd",
    "sparse_latent_rope_tilelang_bwd",
    "sparse_latent_attention_hopper_bwd",
    "sparse_latent_rope_hopper_bwd",
    "lora_grouped_linear_bwd",
    "lora_shared_gate_up_bwd",
    "lora_sonicmoe_up_bwd",
    "lora_sonicmoe_down_bwd",
    "lora_route_bwd",
    "lora_router_logits_bwd",
    "lora_dispatch_bwd",
    "lora_combine_bwd",
    "causal_conv_silu_fla_bwd",
    "causal_conv_silu_fla_input_bwd",
    "causal_conv_silu_qkv_input_bwd",
    "cross_entropy_builtin_triton_bwd",
    "dsa_attention_builtin_sparse_bwd",
    "embedding_builtin_deterministic_bwd",
    "flash_attention_builtin_aten_bwd",
    "gated_rms_norm_fla_bwd",
    "gelu_builtin_aten_explicit_backward_bwd",
    "l2_norm_fla_bwd",
    "layer_norm_builtin_triton_bwd",
    "linear_attention_fla_gated_delta_rule_bwd",
    "moe_builtin_grouped_gemm_bwd",
    "moe_builtin_grouped_gemm_prepare_bwd",
    "moe_builtin_grouped_gemm_finish_bwd",
    "moe_sonicmoe_bwd",
    "sonicmoe_up_bwd",
    "moe_sonicmoe_prepare_bwd",
    "moe_sonicmoe_finish_bwd",
    "partial_rope_builtin_triton_bwd",
    "rms_norm_builtin_triton_bwd",
    "rope_builtin_triton_table_bwd",
    "rope_builtin_triton_analytic_bwd",
    "packed_swiglu_builtin_triton_bwd",
    "packed_swiglu_builtin_triton_legacy_bwd",
    "swiglu_builtin_triton_bwd",
    "swiglu_builtin_triton_legacy_bwd",
}

AUXILIARY_OPERATORS = {
    # Real process groups and their adjoints are checked in test_context_parallel.
    "kimi_delta_attention_context_fwd": importlib.import_module(
        "mlops.providers.fla.context_kda"
    ).forward,
    "kimi_delta_attention_context_bwd": importlib.import_module(
        "mlops.providers.fla.context_kda"
    ).backward,
    "context_exchange": importlib.import_module(
        "mlops.providers.builtin.context_parallel"
    ).exchange,
    "context_shift": importlib.import_module(
        "mlops.providers.builtin.context_parallel"
    ).shift,
    "context_gather": importlib.import_module(
        "mlops.providers.builtin.context_parallel"
    ).gather,
    "context_reduce_scatter": importlib.import_module(
        "mlops.providers.builtin.context_parallel"
    ).reduce_rows,
    "context_sum": importlib.import_module(
        "mlops.providers.builtin.context_parallel"
    ).sum_detached,
    "partial_rope_builtin_triton_fwd_into": partial_rope._forward_into,
    "partial_rope_builtin_triton_bwd_into": partial_rope._backward_into,
    "qwen4_stream_mix_into": qwen4_streams._mix_into,
    "qwen4_stream_inject_into": qwen4_streams._inject_into,
    "lora_projection_add_into": lora_linear._projection_add_into,
    "lora_split_projection_add_into": lora_linear._split_add_into,
    "grouped_rms_norm_fwd_into": grouped_rms_norm._forward_into,
    "l2_norm_fla_fwd_into": fla_hybrid._l2_forward_into,
    "requantize_block_fp8": importlib.import_module(
        "mlops.providers.builtin.block_fp8"
    ).requantize_block_fp8,
    "qwen4_ngram_indices": qwen4_engram.qwen4_ngram_indices,
    "qwen4_compress_keys": qwen4_indexer._compress,
    "select_compressed_blocks": selected_attention.select_compressed_blocks,
    # These backward variants mutate explicit gradient destinations. Their
    # schemas and AOT functionalization are checked by the destination tests.
    "embedding_builtin_deterministic_bwd_accumulate": embedding._accumulate_op,
    "lora_grouped_linear_bwd_accumulate": lora_grouped._accumulate,
    "lora_sonicmoe_up_bwd_accumulate": sonicmoe_lora_destinations.accumulate_up,
    "lora_sonicmoe_down_bwd_accumulate": sonicmoe_lora_destinations.accumulate_down,
    "lora_assignment_layout": routed_rows.layout,
    "routing_counts": routed_rows.routing_counts,
    "sonicmoe_routing_metadata": sonicmoe_moe.routing_metadata,
    "prepare_packed_sequence_metadata": _prepare_op,
    "adamw": _functional_op,
    "adamw_out": _out_op,
    "adamw_": _in_place_op,
    "fused_adamw_": fused_adamw_,
    "master_adamw": _master_functional_op,
    "master_adamw_out": _master_out_op,
    "master_adamw_": _master_in_place_op,
    "moe_builtin_grouped_gemm_finish_bwd_donate_h13": (
        moe_composed._finish_backward_donate_h13_op
    ),
}


def _parameter(*shape, dtype=torch.bfloat16):
    return torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)


def _embedding_args(weight_grad_dtype=None):
    tokens = torch.tensor([[1, 3, 1, 5]], device="cuda")
    return tokens, _parameter(17, 16), weight_grad_dtype


def _rms_norm_args():
    return _parameter(6, 16), _parameter(16), 1e-5


def _builtin_rms_norm_args(weight_grad_dtype=None):
    return (*_rms_norm_args(), weight_grad_dtype)


def _builtin_zero_centered_rms_norm_args(weight_grad_dtype=None):
    return (*_rms_norm_args(), weight_grad_dtype, True)


def _layer_norm_args(weight_grad_dtype=None):
    return _parameter(6, 16), _parameter(16), _parameter(16), 1e-5, weight_grad_dtype


def _rope_args():
    rows, width = 6, 16
    inverse = 1.0 / (
        10_000.0
        ** (torch.arange(0, width, 2, device="cuda", dtype=torch.float32) / width)
    )
    frequencies = torch.outer(
        torch.arange(rows, device="cuda", dtype=torch.float32), inverse
    )
    table = torch.cat((frequencies, frequencies), dim=-1)
    return (
        _parameter(rows, 2, width),
        torch.arange(rows, device="cuda", dtype=torch.int32),
        10_000.0,
        table.cos(),
        table.sin(),
    )


def _partial_rope_args():
    rows, width = 6, 8
    inverse = 1.0 / (
        10_000.0
        ** (torch.arange(0, width, 2, device="cuda", dtype=torch.float32) / width)
    )
    frequencies = torch.outer(
        torch.arange(rows, device="cuda", dtype=torch.float32), inverse
    )
    table = torch.cat((frequencies, frequencies), dim=-1)
    return (
        _parameter(6, 2, 16),
        torch.arange(6, device="cuda", dtype=torch.int32),
        10_000.0,
        width,
        table.cos(),
        table.sin(),
    )


def _swiglu_args():
    return _parameter(6, 32), _parameter(6, 32)


def _packed_swiglu_args():
    return (_parameter(6, 64),)


def _gelu_args():
    return (_parameter(6, 32),)


def _cross_entropy_args():
    return (
        _parameter(7, 31),
        torch.randint(0, 31, (7,), device="cuda"),
        -100,
    )


def _lora_head_args(weight_grad_dtype=None):
    hidden = _parameter(7, 16)
    head_weight = _parameter(31, 16).requires_grad_(False)
    a, b = _parameter(3, 16), _parameter(31, 3)
    targets = torch.randint(0, 31, (7,), device="cuda")
    return (
        hidden,
        head_weight,
        a,
        b,
        targets,
        0.7,
        4,
        7,
        weight_grad_dtype,
        True,
        False,
        True,
        True,
    )


def _head_args(weight_grad_dtype=None):
    return (
        _parameter(7, 16),
        _parameter(31, 16),
        torch.randint(0, 31, (7,), device="cuda"),
        4,
        7,
        weight_grad_dtype,
    )


def _head_objective_args(weight_grad_dtype=None):
    return (
        _parameter(7, 16),
        _parameter(31, 16),
        torch.randint(0, 31, (7,), device="cuda"),
        None,
        None,
        1.0,
        "cross_entropy",
        [torch.ones(7, device="cuda", dtype=torch.bool), torch.ones(7, device="cuda")],
        [],
        4,
        weight_grad_dtype,
        [True, True, False, False],
    )


def _flash_attention_args():
    query = _parameter(8, 4, 64)
    key = _parameter(8, 2, 64)
    value = _parameter(8, 2, 64)
    cu_seqlens = torch.tensor([0, 3, 8, 8], dtype=torch.int32, device="cuda")
    return query, key, value, cu_seqlens, 5, True, None, False


def _dsa_args():
    query = _parameter(8, 2, 16)
    key = _parameter(8, 2, 16)
    value = _parameter(8, 2, 12)
    rows = torch.arange(8, device="cuda", dtype=torch.int32)
    indices = torch.stack((rows, torch.maximum(rows - 1, rows.new_zeros(()))), dim=1)
    return query, key, value, indices, [8]


def _causal_conv_args():
    cumulative = torch.tensor([0, 3, 8], dtype=torch.int64, device="cuda")
    return _parameter(8, 16), _parameter(16, 1, 3), cumulative


def _l2_norm_args():
    return _parameter(8, 2, 16), 1e-6


def _gated_norm_args():
    return _parameter(8, 2, 16), _parameter(8, 2, 16), _parameter(16), 1e-5


def _linear_attention_args():
    empty_cumulative = torch.empty(0, dtype=torch.int64, device="cuda")
    empty_chunks = torch.empty((0, 2), dtype=torch.int64, device="cuda")
    return (
        _parameter(8, 2, 16),
        _parameter(8, 2, 16),
        _parameter(8, 4, 16),
        _parameter(8, 4),
        _parameter(8, 4),
        _parameter(4, dtype=torch.float32),
        _parameter(4, dtype=torch.float32),
        empty_cumulative,
        empty_chunks,
        0.25,
    )


def _moe_args(weight_grad_dtype=None, swiglu_limit=None):
    return (
        _parameter(8, 32),
        _parameter(8, 32),
        # nn.Linear orientation, with an expert width that is neither the
        # model width nor half of it, so an orientation slip changes a shape.
        _parameter(4, 32),
        _parameter(4, 48, 32),
        _parameter(4, 32, 24),
        torch.empty(0, device="cuda", dtype=torch.bfloat16),
        2,
        "softmax_then_topk",
        1,
        1,
        1.0,
        [8],
        "float32",
        weight_grad_dtype,
        swiglu_limit,
    )


def _moe_prepare_args(weight_grad_dtype=None):
    arguments = _moe_args(weight_grad_dtype)
    return (
        arguments[0],
        arguments[2],
        arguments[3],
        arguments[5],
        arguments[6],
        arguments[7],
        arguments[8],
        arguments[9],
        arguments[10],
        arguments[11],
        arguments[12],
        arguments[13],
    )


def _moe_finish_args(weight_grad_dtype=None, swiglu_limit=None):
    arguments = _moe_args(weight_grad_dtype)
    prepared = moe_composed._prepare_op(*_moe_prepare_args(weight_grad_dtype))
    return (
        prepared[9],
        arguments[4],
        prepared[4],
        prepared[6],
        prepared[7],
        prepared[8],
        arguments[1],
        arguments[6],
        weight_grad_dtype,
        swiglu_limit,
    )


def _fp8_moe_args(weight_grad_dtype=None, swiglu_limit=None):
    """The MoE arguments with every width a multiple of 16 (E4M3 row pitch),
    the expert weights as the operators see FP8 containers: their E4M3 rows
    in place and the other components in the trailing list."""
    from mlops.expert_parallel.quack.parameters.fp8 import QuackFP8Weight

    arguments = list(_moe_args(weight_grad_dtype, swiglu_limit))
    w13 = QuackFP8Weight.quantize(_parameter(4, 96, 32).detach(), interleaved=True)
    w2 = QuackFP8Weight.quantize(_parameter(4, 32, 48).detach())  # w2 [E, D, F]
    arguments[3], arguments[4] = w13._data, w2._data
    components = [
        w13._transposed,
        w13._scale,
        w13._transposed_scale,
        w2._transposed,
        w2._scale,
        w2._transposed_scale,
    ]
    arguments[13] = weight_grad_dtype or torch.bfloat16  # resolved for FP8 math
    return tuple(arguments), components


def _block_moe_args(weight_grad_dtype=None, swiglu_limit=None):
    """The FP8 arguments with `BlockFP8Weight` containers: E4M3 data in place,
    each weight's block scales in the trailing list."""
    from mlops.block_fp8 import BlockFP8Weight

    arguments = list(_moe_args(weight_grad_dtype, swiglu_limit))
    w13 = BlockFP8Weight.quantize(_parameter(4, 96, 32).detach())
    w2 = BlockFP8Weight.quantize(_parameter(4, 32, 48).detach())
    arguments[3], arguments[4] = w13._data, w2._data
    arguments[13] = weight_grad_dtype or torch.bfloat16  # resolved for FP8 math
    return tuple(arguments), [w13._scale, w2._scale]


def _components_per_weight(compute_precision):
    return 1 if compute_precision == "fp8_block" else 3


def _sonicmoe_moe_args(
    weight_grad_dtype=None, compute_precision="native", swiglu_limit=None
):
    # The probe runs before any FP8 container is built: quantizing to E4M3
    # needs a GPU that has it, and the probe skips one that does not.
    arguments, components = _moe_args(weight_grad_dtype, swiglu_limit), []
    probe = list(arguments[:5])
    if compute_precision != "native":
        probe[3] = _parameter(4, 96, 32)
        probe[4] = _parameter(4, 32, 48)
    if not sonicmoe_moe.supports(
        *probe,
        surface="semantic",
        top_k=arguments[6],
        routing_mode=arguments[7],
        lengths=arguments[11],
        compute_precision=None if compute_precision == "native" else compute_precision,
    ):
        pytest.skip(
            "SonicMoE needs a Hopper or Blackwell GPU with its extras"
            + (
                f" (SM90 for {compute_precision})"
                if compute_precision != "native"
                else ""
            )
        )
    if compute_precision == "fp8_block":
        arguments, components = _block_moe_args(weight_grad_dtype, swiglu_limit)
    elif compute_precision != "native":
        arguments, components = _fp8_moe_args(weight_grad_dtype, swiglu_limit)
    # The builtin operator's arguments end ``weight_grad_dtype, swiglu_limit``;
    # SonicMoE's take the compute precision between them.
    return (*arguments[:14], compute_precision, arguments[14], components)


def _sonicmoe_prepare_args(weight_grad_dtype=None, compute_precision="native"):
    arguments = _sonicmoe_moe_args(weight_grad_dtype, compute_precision)
    return (
        *(arguments[index] for index in (0, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)),
        arguments[16][: _components_per_weight(compute_precision)],
    )


def _sonicmoe_up_args(weight_grad_dtype=None):
    args = _sonicmoe_prepare_args(weight_grad_dtype)
    x, _, weight, _, top_k = args[:5]
    flat = x.reshape(-1, x.shape[-1])
    ids = torch.arange(flat.shape[0] * top_k, device=x.device, dtype=torch.int32)
    offsets, gather, _, reverse = sonicmoe_moe.routing_metadata(
        ids.view(-1, top_k) % weight.shape[0], weight.shape[0]
    )
    return flat, weight, offsets, gather, reverse, top_k, weight_grad_dtype, None


def _sonicmoe_prepare_activated_args():
    return (*_sonicmoe_prepare_args()[:-2], None)


def _sonicmoe_finish_args(
    weight_grad_dtype=None, compute_precision="native", swiglu_limit=None
):
    arguments = _sonicmoe_moe_args(weight_grad_dtype, compute_precision, swiglu_limit)
    prepared = sonicmoe_moe_composed._prepare_op(
        *_sonicmoe_prepare_args(weight_grad_dtype, compute_precision)
    )
    return (
        prepared[10],
        arguments[4],
        prepared[4],
        prepared[6],
        prepared[7],
        prepared[8],
        prepared[9],
        arguments[1],
        arguments[6],
        arguments[13],
        compute_precision,
        arguments[15],
        arguments[16][_components_per_weight(compute_precision) :],
    )


def _sonicmoe_fp8_args(weight_grad_dtype=None):
    return _sonicmoe_moe_args(weight_grad_dtype, "fp8_current")


def _sonicmoe_fp8_prepare_args(weight_grad_dtype=None):
    return _sonicmoe_prepare_args(weight_grad_dtype, "fp8_current")


def _sonicmoe_fp8_finish_args(weight_grad_dtype=None):
    return _sonicmoe_finish_args(weight_grad_dtype, "fp8_current")


def _sonicmoe_lora_routing():
    """16 expert-sorted rows, four per expert, from 8 tokens with top_k 2: row
    ``r`` is token ``r % 8``, slot ``r // 8``; (offsets, gather, scatter,
    reverse) as SonicMoE's metadata lays them out."""
    rows = torch.arange(16, device="cuda")
    token, slot = rows % 8, rows // 8
    offsets = torch.arange(0, 17, 4, device="cuda", dtype=torch.int32)
    gather = token.to(torch.int32)
    scatter = (token * 2 + slot).to(torch.int32)
    reverse = torch.empty(16, device="cuda", dtype=torch.int32)
    reverse[scatter.long()] = rows.to(torch.int32)
    return offsets, gather, scatter, reverse


def _sonicmoe_lora_skip():
    hidden = torch.empty(16, 32, device="cuda", dtype=torch.bfloat16)
    gate_up = torch.empty(4, 48, 32, device="cuda", dtype=torch.bfloat16)
    down = torch.empty(4, 32, 24, device="cuda", dtype=torch.bfloat16)
    if not sonicmoe_lora.supports(hidden, gate_up, down):
        pytest.skip("SonicMoE needs a Hopper or Blackwell GPU with its extras")


def _router_logits_args():
    return _parameter(8, 32), _parameter(4, 32, dtype=torch.float32)


def _shared_gate_up_args():
    # Nonuniform routing with one empty expert and two choices per token.
    ids = torch.tensor(
        [[2, 0], [0, 3], [3, 2], [2, 3]], device="cuda", dtype=torch.int32
    )
    order, offsets, slots = routed_rows.layout(ids, 4)
    return (
        _parameter(8, 64),
        _parameter(4, 32),
        _parameter(4, 64, 16),
        offsets,
        order,
        slots,
        1.25,
        None,
    )


def _sum_rows_args():
    order = torch.randperm(24, dtype=torch.int32, device="cuda")
    slots = torch.argsort(order).to(torch.int32).reshape(8, 3)
    return _parameter(24, 32), order, slots


def _mx_expert_args(mode):
    x = _parameter(8, 64)
    payload = torch.randn(2, 64, 64, device="cuda").to(torch.float8_e4m3fn)
    scales = torch.full((2, 64, 2), 122, dtype=torch.uint8, device="cuda")
    ends = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
    if mode == "portable":
        return x, payload, scales, ends, None, False
    if not groupwise_experts.checkpoint_cuda_available(x.device, payload.dtype):
        pytest.skip("checkpoint MXFP8 requires hardware E4M3 conversion")
    if mode == "dgrad":
        return x.detach(), payload, scales, ends, None, torch.tensor(17, device="cuda")
    if mode == "block_scaled" and torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("native MXFP8 MMA is registered for SM120")
    if mode in ("routed", "lora"):
        order = torch.tensor([0, 3, 6, 1, 2, 4, 5, 7], device="cuda", dtype=torch.int32)
        slots = order.argsort().int().reshape(4, 2)
        if mode == "lora":
            a = torch.ones(2, 2, 64, device="cuda", dtype=torch.bfloat16)
            return (
                x[:4].detach(),
                payload,
                scales,
                ends,
                None,
                None,
                order,
                slots,
                a,
                None,
                False,
                False,
                False,
            )
        return (
            x[:4].detach(),
            payload,
            scales,
            ends,
            None,
            None,
            order,
            slots,
            True,
            False,
        )
    # DGRAD draws random values. The fixed-seed case checks its own dispatcher contract.
    return x.detach(), payload, scales, ends, None, None


def _sonicmoe_metadata_args():
    _sonicmoe_lora_skip()
    route_ids = torch.tensor(
        [[0, 2], [1, 3], [3, 0], [2, 1], [0, 1], [3, 2], [1, 0], [2, 3]],
        device="cuda",
        dtype=torch.int32,
    )
    return route_ids, 4


def _sonicmoe_lora_up_args(weight_grad_dtype=None, swiglu_limit=None):
    _sonicmoe_lora_skip()
    offsets, gather, _scatter, reverse = _sonicmoe_lora_routing()
    return (
        _parameter(8, 32),  # the tokens
        gather,
        reverse,
        _parameter(4, 48, 32),
        _parameter(4, 16, 32),  # a13 [E, r, H]
        _parameter(4, 48, 16),  # b13 [E, 2I, r], interleaved and scaled
        offsets,
        2,
        weight_grad_dtype,
        True,
        True,
        True,
        swiglu_limit,
        [],
    )


def _sonicmoe_lora_down_args(weight_grad_dtype=None, swiglu_limit=None):
    _sonicmoe_lora_skip()
    offsets, gather, scatter, reverse = _sonicmoe_lora_routing()
    return (
        torch.randn(16, 24, device="cuda", dtype=torch.bfloat16),  # a = swiglu(h)
        _parameter(16, 48),  # h, the differentiable input
        _parameter(4, 32, 24),
        _parameter(4, 16, 24),  # a2 [E, r, I]
        _parameter(4, 32, 16),  # b2 [E, H, r], scaled
        offsets,
        gather,
        scatter,
        reverse,
        torch.rand(16, device="cuda", requires_grad=True),  # scores, token-slot order
        _parameter(8, 32),  # the residual
        2,
        weight_grad_dtype,
        True,
        True,
        True,
        swiglu_limit,
        [],
    )


# Small enough that the test parameters' pre-activations cross it.
_LIMIT = 2.0

OPCHECK_CASES = (
    ("lora_shared_gate_up", lora_shared_outer._gate_up, _shared_gate_up_args),
    (
        "lora_split_projection_add",
        lora_linear._split_add,
        lambda: (
            _parameter(2, 7, 384),
            _parameter(2, 7, 32),
            _parameter(384, 16),
            1.25,
            [128, 256],
        ),
    ),
    (
        "lora_projection_add",
        lora_linear._projection_add,
        lambda: (_parameter(2, 7, 28), _parameter(2, 7, 5), _parameter(28, 5), 1.25),
    ),
    (
        "qwen4_normalized_dot",
        qwen4_normalized_dot._dot,
        lambda: (
            _parameter(2, 7, 3, 32),
            _parameter(2, 7, 3, 32),
            _parameter(3, 32),
            _parameter(3, 32),
            1e-6,
            None,
        ),
    ),
    (
        "grouped_rms_norm",
        grouped_rms_norm._forward,
        lambda: (_parameter(2, 7, 3, 32), _parameter(3, 32), 1e-5, True, None),
    ),
    (
        "qwen4_stream_mix",
        qwen4_streams._mix,
        lambda: (_parameter(2, 7, 3, 32), _parameter(2, 7, 3, 32)),
    ),
    (
        "qwen4_stream_inject",
        qwen4_streams._inject,
        lambda: (_parameter(2, 7, 3, 32), _parameter(2, 7, 32), _parameter(2, 7, 3)),
    ),
    (
        "qwen4_ple_conv",
        qwen4_engram._conv,
        lambda: (
            _parameter(1, 7, 32),
            _parameter(32, 3),
            torch.arange(7, device="cuda")[None],
            _parameter(1, 7, 32),
            2,
        ),
    ),
    (
        "selected_block_gqa",
        selected_attention._fwd,
        lambda: (
            _parameter(1, 13, 4, 32),
            _parameter(1, 13, 2, 32),
            _parameter(1, 13, 2, 32),
            torch.zeros(1, 13, 1, dtype=torch.int32, device="cuda"),
            4,
        ),
    ),
    (
        "normalized_message_gate",
        message_gate._gate,
        lambda: (
            _parameter(2, 7, 16),
            _parameter(2, 7, 16),
            _parameter(2, 7, 4).float(),
            _parameter(16, 4).float(),
            _parameter(16, 4).float(),
            _parameter(16),
            1e-6,
            torch.bfloat16,
        ),
    ),
    (
        "dynamic_residual_conv",
        dynamic_residual_conv.dynamic_residual_conv,
        lambda: (
            _parameter(2, 7, 16),
            _parameter(4, 16),
            _parameter(2, 7, 2, 4),
            torch.arange(7, device="cuda")[None],
        ),
    ),
    (
        "packed_residual_conv",
        inkling_activation.packed_residual_conv,
        lambda: (
            _parameter(2, 7, 16),
            _parameter(16, 1, 4),
            torch.arange(7, device="cuda")[None],
        ),
    ),
    (
        "projected_relative_gqa",
        projected_relative_gqa,
        lambda: (
            _parameter(1, 4, 19, 16),
            _parameter(1, 2, 19, 16),
            _parameter(1, 2, 19, 16),
            _parameter(1, 4, 19, 4),
            _parameter(4, 7),
            _parameter(1, 4, 19, 1),
            torch.arange(19, device="cuda")[None],
            5,
            1,
        ),
    ),
    (
        "relative_gqa_fused",
        relative_gqa_fused,
        lambda: (
            _parameter(1, 4, 19, 16),
            _parameter(1, 2, 19, 16),
            _parameter(1, 2, 19, 16),
            _parameter(1, 4, 19, 4),
            _parameter(1, 4, 19, 1),
            torch.arange(19, device="cuda")[None],
            5,
        ),
    ),
    (
        "residual_tap_mix",
        inkling_activation.residual_tap_mix,
        lambda: (
            _parameter(2, 7, 8, 3, dtype=torch.float32),
            _parameter(8, 3, dtype=torch.float32),
            _parameter(2, 7, 8, dtype=torch.float32),
            2.0,
            True,
        ),
    ),
    (
        "routed_softcapped_swiglu",
        inkling_activation.routed_softcapped_swiglu,
        lambda: (_parameter(35, 16), _parameter(35, 1, dtype=torch.float32), 4.0, 25.0),
    ),
    (
        "sigmoid_gated_value",
        inkling_activation.sigmoid_gated_value,
        lambda: (_parameter(2, 7, 16), _parameter(2, 7, 16)),
    ),
    (
        "relative_gqa_query_blocks",
        relative_gqa_query_blocks,
        lambda: (
            _parameter(1, 4, 9, 16),
            _parameter(1, 2, 9, 16),
            _parameter(1, 2, 9, 16),
            _parameter(1, 4, 9, 4),
            _parameter(1, 4, 9, 1),
            torch.arange(9, device="cuda").unsqueeze(0),
            5,
            3,
        ),
    ),
    (
        "attention_residual_streams",
        attention_residual_streams,
        lambda: (
            [_parameter(2, 32), _parameter(2, 32)],
            _parameter(4, 32, dtype=torch.float32),
            1e-5,
        ),
    ),
    (
        "attention_residual",
        attention_residual,
        lambda: (
            _parameter(2, 3, 32, dtype=torch.float32),
            _parameter(4, 32, dtype=torch.float32),
            1e-6,
        ),
    ),
    (
        "l2_clip_scale",
        l2_clip_scale,
        lambda: (_parameter(3, 32), 2.0, 1e-6),
    ),
    (
        "clip_vector_norm",
        _clip_vector_norm,
        lambda: (_parameter(1, 3, 2, 16), 2.0, _parameter(2, 16), 1e-6),
    ),
    (
        "rms_concat",
        rms_norm._rms_concat,
        lambda: (_parameter(3, 32), _parameter(3, 32), 1e-6, torch.bfloat16),
    ),
    (
        "rms_normalize_fp32",
        rms_norm.rms_normalize_fp32,
        lambda: (_parameter(3, 32), 1e-6),
    ),
    (
        "rms_gain_cast",
        rms_norm._gain_cast,
        lambda: (
            _parameter(3, 32, dtype=torch.float32),
            _parameter(32),
            1e-6,
            torch.bfloat16,
        ),
    ),
    (
        "stable_normalized_sigmoid_topk",
        routing._stable_normalized,
        lambda: (
            # Opcheck sums all differentiable outputs into the first (integer ID) tensor.
            # The router test exercises dynamic AOT backward through its weights directly.
            torch.randn(7, 8, device="cuda"),
            torch.zeros(8, device="cuda"),
            3,
            1,
            1,
            1.75,
        ),
    ),
    (
        "groupwise_expert_fp8",
        groupwise_experts._product,
        partial(_mx_expert_args, "portable"),
    ),
    (
        "microscaled_expert_fp8",
        groupwise_experts._native,
        partial(_mx_expert_args, "native"),
    ),
    (
        "routed_microscaled_expert_fp8",
        microscaled_experts._routed,
        partial(_mx_expert_args, "routed"),
    ),
    (
        "routed_microscaled_lora_up_fp8",
        microscaled_experts._lora_up,
        partial(_mx_expert_args, "lora"),
    ),
    (
        "block_scaled_mxfp8_expert_linear",
        microscaled_experts._scaled,
        partial(_mx_expert_args, "block_scaled"),
    ),
    (
        "microscaled_dgrad_fp8",
        groupwise_experts._mx_dgrad,
        partial(_mx_expert_args, "dgrad"),
    ),
    ("cross_entropy", cross_entropy._forward_op, _cross_entropy_args),
    ("embedding", embedding._forward_op, _embedding_args),
    ("rms_norm_builtin", rms_norm_builtin._forward_op, _builtin_rms_norm_args),
    (
        "rms_norm_builtin_zero_centered",
        rms_norm_builtin._forward_op,
        _builtin_zero_centered_rms_norm_args,
    ),
    ("layer_norm", layer_norm._forward_op, _layer_norm_args),
    ("rope_table", rope._table_forward_op, _rope_args),
    ("rope_analytic", rope._analytic_forward_op, _rope_args),
    ("partial_rope", partial_rope._forward_op, _partial_rope_args),
    ("swiglu", swiglu._forward_op, _swiglu_args),
    ("swiglu_legacy", swiglu._legacy_forward_op, _swiglu_args),
    ("packed_swiglu", swiglu._packed_forward_op, _packed_swiglu_args),
    (
        "packed_swiglu_legacy",
        swiglu._packed_legacy_forward_op,
        _packed_swiglu_args,
    ),
    ("gelu", gelu._forward_op, _gelu_args),
    ("head", head._forward_op, _head_args),
    ("head_objective", head_objective._forward_op, _head_objective_args),
    ("lora_head", lora_head._forward_op, _lora_head_args),
    ("flash_attention", flash_attention._forward_op, _flash_attention_args),
    ("dsa_attention", dsa._attention_forward_op, _dsa_args),
    ("causal_conv", fla_hybrid._causal_forward_op, _causal_conv_args),
    ("l2_norm", fla_hybrid._l2_forward_op, _l2_norm_args),
    ("gated_rms_norm", fla_hybrid._gated_forward_op, _gated_norm_args),
    ("linear_attention", fla_hybrid._linear_forward_op, _linear_attention_args),
    ("moe", moe._forward_op, _moe_args),
    ("moe_prepare", moe_composed._prepare_op, _moe_prepare_args),
    ("moe_finish", moe_composed._finish_op, _moe_finish_args),
    ("moe_sonicmoe", sonicmoe_moe._forward_op, _sonicmoe_moe_args),
    ("sonicmoe_up", sonicmoe_moe_composed.up.project, _sonicmoe_up_args),
    ("moe_sonicmoe_prepare", sonicmoe_moe_composed._prepare_op, _sonicmoe_prepare_args),
    (
        "moe_sonicmoe_prepare_activated",
        sonicmoe_moe_composed._prepare_activated_op,
        _sonicmoe_prepare_activated_args,
    ),
    ("moe_sonicmoe_finish", sonicmoe_moe_composed._finish_op, _sonicmoe_finish_args),
    ("moe_sonicmoe_fp8", sonicmoe_moe._forward_op, _sonicmoe_fp8_args),
    (
        "moe_sonicmoe_fp8_prepare",
        sonicmoe_moe_composed._prepare_op,
        _sonicmoe_fp8_prepare_args,
    ),
    (
        "moe_sonicmoe_fp8_finish",
        sonicmoe_moe_composed._finish_op,
        _sonicmoe_fp8_finish_args,
    ),
    # One-copy block-scaled containers (the names carry "fp8": no schema
    # check, as for the two-copy containers).
    (
        "moe_sonicmoe_fp8_block",
        sonicmoe_moe._forward_op,
        partial(_sonicmoe_moe_args, compute_precision="fp8_block"),
    ),
    (
        "moe_sonicmoe_fp8_block_prepare",
        sonicmoe_moe_composed._prepare_op,
        partial(_sonicmoe_prepare_args, compute_precision="fp8_block"),
    ),
    (
        "moe_sonicmoe_fp8_block_finish",
        sonicmoe_moe_composed._finish_op,
        partial(_sonicmoe_finish_args, compute_precision="fp8_block"),
    ),
    ("lora_sonicmoe_up", sonicmoe_lora._up_forward, _sonicmoe_lora_up_args),
    ("lora_sonicmoe_down", sonicmoe_lora._down_forward, _sonicmoe_lora_down_args),
    (
        "sonicmoe_routing_metadata",
        sonicmoe_moe.routing_metadata,
        _sonicmoe_metadata_args,
    ),
    ("lora_router_logits", routed_rows._router_logits, _router_logits_args),
    ("lora_sum_rows", routed_rows.sum_rows, _sum_rows_args),
    # The operators that carry a SwiGLU limit, with one that clips.
    *(
        (f"{name}_swiglu_limit", operator, partial(make, swiglu_limit=_LIMIT))
        for name, operator, make in (
            ("moe", moe._forward_op, _moe_args),
            ("moe_finish", moe_composed._finish_op, _moe_finish_args),
            ("moe_sonicmoe", sonicmoe_moe._forward_op, _sonicmoe_moe_args),
            (
                "moe_sonicmoe_finish",
                sonicmoe_moe_composed._finish_op,
                _sonicmoe_finish_args,
            ),
            (
                "moe_sonicmoe_fp8",
                sonicmoe_moe._forward_op,
                partial(_sonicmoe_moe_args, compute_precision="fp8_current"),
            ),
            (
                "moe_sonicmoe_fp8_finish",
                sonicmoe_moe_composed._finish_op,
                partial(_sonicmoe_finish_args, compute_precision="fp8_current"),
            ),
            (
                "moe_sonicmoe_fp8_block",
                sonicmoe_moe._forward_op,
                partial(_sonicmoe_moe_args, compute_precision="fp8_block"),
            ),
            (
                "moe_sonicmoe_fp8_block_finish",
                sonicmoe_moe_composed._finish_op,
                partial(_sonicmoe_finish_args, compute_precision="fp8_block"),
            ),
            ("lora_sonicmoe_up", sonicmoe_lora._up_forward, _sonicmoe_lora_up_args),
            (
                "lora_sonicmoe_down",
                sonicmoe_lora._down_forward,
                _sonicmoe_lora_down_args,
            ),
        )
    ),
    # The operations that return weight gradients, asked for them at fp32.
    *(
        (f"{name}_fp32_weight_gradients", operator, partial(make, torch.float32))
        for name, operator, make in (
            ("embedding", embedding._forward_op, _embedding_args),
            ("rms_norm_builtin", rms_norm_builtin._forward_op, _builtin_rms_norm_args),
            ("layer_norm", layer_norm._forward_op, _layer_norm_args),
            ("head", head._forward_op, _head_args),
            ("head_objective", head_objective._forward_op, _head_objective_args),
            ("lora_head", lora_head._forward_op, _lora_head_args),
            ("moe", moe._forward_op, _moe_args),
            ("moe_prepare", moe_composed._prepare_op, _moe_prepare_args),
            ("moe_finish", moe_composed._finish_op, _moe_finish_args),
            ("moe_sonicmoe", sonicmoe_moe._forward_op, _sonicmoe_moe_args),
            (
                "moe_sonicmoe_prepare",
                sonicmoe_moe_composed._prepare_op,
                _sonicmoe_prepare_args,
            ),
            (
                "moe_sonicmoe_finish",
                sonicmoe_moe_composed._finish_op,
                _sonicmoe_finish_args,
            ),
            ("lora_sonicmoe_up", sonicmoe_lora._up_forward, _sonicmoe_lora_up_args),
            (
                "lora_sonicmoe_down",
                sonicmoe_lora._down_forward,
                _sonicmoe_lora_down_args,
            ),
        )
    ),
)


def test_custom_op_manifest_covers_dispatch_namespace():
    registered = set(torch.ops.mlops._dir)
    assert registered == (
        set(FORWARD_OPERATORS) | BACKWARD_OPERATORS | set(AUXILIARY_OPERATORS)
    )


def test_dependency_layers_do_not_bypass_semantic_operations():
    forbidden_roots = {
        "reference_models",
        "dataflow",
        "reference_models.prototypes",
    }
    for path in PACKAGE_ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not any(
                    node.module.startswith(root) for root in forbidden_roots
                ), path
            elif isinstance(node, ast.Import):
                assert not any(
                    alias.name.startswith(root)
                    for alias in node.names
                    for root in forbidden_roots
                ), path

    for path in (PACKAGE_ROOT / "kernels").glob("*.py"):
        source = path.read_text()
        assert "provider_registry" not in source, path
        # KERNELS.md: the only custom ops here are the router GEMM's autograd boundary.
        if path.name != "router_op.py":
            assert "torch.library.custom_op" not in source, path


@pytest.mark.parametrize(
    "name",
    [
        "head_loss_builtin_chunked_fwd",
        "lora_head_loss_builtin_chunked_fwd",
        "head_objective_builtin_chunked_fwd",
    ],
)
def test_one_pass_heads_declare_gradient_retention(name):
    assert getattr(torch.ops.mlops, name).default.retain_for_backward is True


@pytest.mark.parametrize("name", sorted(set(FORWARD_OPERATORS) | BACKWARD_OPERATORS))
def test_registered_operator_schema_is_functional(name):
    schema = getattr(torch.ops.mlops, name).default._schema
    assert all(argument.alias_info is None for argument in schema.arguments)
    assert all(result.alias_info is None for result in schema.returns)
    assert "!" not in str(schema)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "_name,operator,make_args",
    OPCHECK_CASES,
    ids=[case[0] for case in OPCHECK_CASES],
)
def test_custom_op_registration_contract(_name, operator, make_args):
    utilities = [
        "test_schema",
        "test_autograd_registration",
        "test_faketensor",
        "test_aot_dispatch_dynamic",
    ]
    if "fp8" in _name:
        # SchemaCheckMode's mutation check does arithmetic on every input,
        # which E4M3 tensors have no kernels for; the schema itself is the
        # same one the bf16 case checks.
        utilities.remove("test_schema")
    results = torch.library.opcheck(operator, make_args(), test_utils=tuple(utilities))
    assert set(results.values()) == {"SUCCESS"}


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("op", [rope._table_backward_op, rope._analytic_backward_op])
def test_rope_backward_head_major_cotangent(op):
    # A head exchange can supply a dense, non-row-major cotangent. Inductor
    # guards the exact output strides it observes during fake tracing.
    value, *args = _rope_args()
    grad = value.detach().transpose(0, 1).contiguous().transpose(0, 1)
    assert not grad.is_contiguous()
    actual = op(grad, *args)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, op(grad.contiguous(), *args), atol=0, rtol=0)
    positions, _, cos, sin = args
    source = value.detach().float().requires_grad_()
    lo, hi = source.chunk(2, dim=-1)
    rotated = (
        source * cos[positions, None] + torch.cat((-hi, lo), -1) * sin[positions, None]
    )
    (reference,) = torch.autograd.grad(rotated, source, grad)
    torch.testing.assert_close(actual, reference.to(grad.dtype))
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = op(grad, *args)
    assert fake.stride() == actual.stride()
