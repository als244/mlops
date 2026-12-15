"""Public semantic tensor operations with ordinary PyTorch autograd."""

from . import optim as optim
from . import qwen4 as qwen4
from .block_fp8 import requantize_block_fp8
from .causal_conv import causal_conv_silu, causal_conv_silu_qkv
from .cross_entropy import cross_entropy
from .dispatch.context import apply_environment_overrides
from .dsa import (
    dsa_attention,
    sparse_latent_attention,
)
from .dsa_indexer import (
    dsa_indexer_key_norm,
    dsa_selection_override,
    index_scores,
    pooled_topk,
    selection_mask,
    topk_indices,
)
from .embedding import embedding, scaled_fp8_embedding
from .flash_attention import flash_attention
from .gated_rms_norm import gated_rms_norm
from .gelu import gelu
from .head import head_loss
from .head_objective import head_objective
from .hyper_connection import (
    mhc_coefficients,
    mhc_combine,
    mhc_normalize_streams,
    mhc_pre,
)
from .kda import kda_decay, kimi_delta_attention
from .l2_norm import l2_norm
from .layer_norm import layer_norm
from .linear_attention import linear_attention
from .linear_mixer import linear_mixer
from .lora_head import lora_head_loss
from .mla import sparse_mla
from .moe import moe
from .partial_rope import partial_rope
from .providers.builtin.grouped_rms_norm import grouped_rms_norm
from .rms_norm import rms_norm
from .rope import rope
from .rope_tables import build_rope_tables
from .routing import sigmoid_topk
from .selected_attention import select_compressed_blocks, selected_block_attention
from .sequence_metadata import prepare_packed_sequence_metadata
from .swiglu import packed_swiglu, swiglu
from .vision import interleaved_rope_tables, vision_attention

# One choice for a whole process tree, if the environment makes it.
_environment_choices = apply_environment_overrides()

__all__ = [
    "build_rope_tables",
    "causal_conv_silu",
    "causal_conv_silu_qkv",
    "cross_entropy",
    "dsa_attention",
    "dsa_indexer_key_norm",
    "dsa_selection_override",
    "embedding",
    "flash_attention",
    "gated_rms_norm",
    "gelu",
    "grouped_rms_norm",
    "head_loss",
    "head_objective",
    "index_scores",
    "interleaved_rope_tables",
    "kda_decay",
    "kimi_delta_attention",
    "l2_norm",
    "layer_norm",
    "linear_attention",
    "linear_mixer",
    "lora_head_loss",
    "mhc_coefficients",
    "mhc_combine",
    "mhc_normalize_streams",
    "mhc_pre",
    "moe",
    "packed_swiglu",
    "partial_rope",
    "pooled_topk",
    "prepare_packed_sequence_metadata",
    "requantize_block_fp8",
    "rms_norm",
    "rope",
    "scaled_fp8_embedding",
    "select_compressed_blocks",
    "selected_block_attention",
    "selection_mask",
    "sigmoid_topk",
    "sparse_latent_attention",
    "sparse_mla",
    "swiglu",
    "topk_indices",
    "vision_attention",
]
