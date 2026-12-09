"""Feature-gated residual streams and packed lexical memory for the Qwen4 decoder."""

from .providers.builtin.qwen4_engram import qwen4_ngram_indices as ngram_indices
from .providers.builtin.qwen4_engram import qwen4_ple_conv as ple_conv
from .providers.builtin.qwen4_indexer import qwen4_compress_keys as compress_keys
from .providers.builtin.qwen4_normalized_dot import normalized_dot
from .providers.builtin.qwen4_streams import qwen4_stream_inject as stream_inject
from .providers.builtin.qwen4_streams import qwen4_stream_mix as stream_mix

__all__ = [
    "compress_keys",
    "ngram_indices",
    "normalized_dot",
    "ple_conv",
    "stream_inject",
    "stream_mix",
]
