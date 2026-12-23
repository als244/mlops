# Attention, routing and residual-mixing operations

These general tensor operations are exported from `mlops` and use ordinary
PyTorch autograd. CUDA work uses the current PyTorch stream. The caller supplies
tensors and sequence metadata; it owns model composition, memory placement and
task scheduling.

## Contents

- [Installation and usage](#installation-and-usage)
- [Context parallelism](#context-parallelism)
- [Routing and expert activation](#routing-and-expert-activation)
- [Hyper-connections](#hyper-connections)
- [KDA](#kda)
- [Pooled indexing](#pooled-indexing)
- [Compressed blocks and grouped-query attention](#compressed-blocks-and-grouped-query-attention)
- [Sparse attention and MLA](#sparse-attention-and-mla)
- [Precision](#precision)
- [Validation and scope](#validation-and-scope)
- [Source attribution](#source-attribution)

## Installation and usage

```bash
python -m pip install -e '.[fla,tilelang]'
python -m pytest -ra tests/operations
```

The optional extras pin the tested FLA/fla-core 0.5.2 and TileLang 0.1.15
interfaces. The package otherwise uses the normal MLOps PyTorch/Triton
environment. Importing `mlops` or `mlops.bootstrap` does not load FLA or TileLang.
FLA and TileLang load only when their kernels are called.

```python
import torch
from mlops import packed_swiglu, sigmoid_topk

x = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
activation = torch.compile(packed_swiglu, fullgraph=True)(x, limit=10.0)
activation.backward(torch.randn_like(activation))

logits = torch.randn(32, 64, device="cuda", dtype=torch.float32)
bias = torch.zeros(64, device="cuda", dtype=torch.float32)
expert_ids, expert_weights = sigmoid_topk(logits, bias, top_k=8)
```

Model composition, learned dense/LoRA projections, checkpoint mapping, and
training engines remain outside these operations. Functions are organized by
math, not by a model family.

| Module | Public operations |
|---|---|
| `kda.py` | `kimi_delta_attention`, `kda_decay` |
| `dsa.py`, `dsa_indexer.py` | `sparse_latent_attention`, `pooled_topk` alongside existing DSA APIs |
| `mla.py` | `sparse_mla` |
| `hyper_connection.py` | `mhc_pre`, `mhc_combine` (plus composition helpers) |
| `routing.py` | `sigmoid_topk` |
| Existing activation/normalization APIs | `swiglu(..., limit=...)`, `packed_swiglu(..., limit=...)`, `gated_rms_norm(..., activation="sigmoid")` |

KDA, tied-latent sparse attention, pooled selection and mHC use the normal
implementation registry. Their dispatcher operators live under `torch.ops.mlops`;
import `mlops.bootstrap` before loading exported artifacts in a fresh process.
Differentiable atomic attention operations also expose
`mlops.explicit.kimi_delta_attention` and
`mlops.explicit.sparse_latent_attention` for caller-managed forward residuals and
backward calls. Pooled top-k is non-differentiable; `mhc_pre` and `mhc_combine`
differentiate through autograd alone; the remaining functions compose
ordinary differentiable PyTorch operations.

See [OPS.md](OPS.md) for signatures and [ARCHITECTURE.md](ARCHITECTURE.md)
for the separation between semantic functions, registrations and kernels.

## Context parallelism

`mlops.context_parallel` exchanges rows for heads on an ordered process group.
The caller creates and destroys the group. Register it once per worker before
running the graph and keep the binding live through backward.

```python
from mlops.context_parallel import ContextGroup, context_attention

with ContextGroup("context", group):
    out = context_attention(
        q, k, v, cu_seqlens, max_seqlen, size=group.size(), name="context"
    )
    out.backward(local_grad)
```

Each peer owns the same number of consecutive rows. Group order must agree
with row order. For `P` workers and `T` total rows, rank `r` owns rows
`[r * T / P, (r + 1) * T / P)`. Use a stable group name for graph capture.
The runtime binding must exist on every worker through the last replay.

| Argument | Meaning |
| --- | --- |
| `q` | Local queries of shape `[T/P, Hq, D]` |
| `k`, `v` | Local keys and values of shape `[T/P, Hkv, D]` |
| `cu_seqlens` | The same device int32 cumulative offsets from 0 through `T` on every worker |
| `max_seqlen` | Upper bound on the longest whole document |
| `size`, `name` | Worker count and registered group name. Size one calls local attention directly. |

The result has the shape and row order of `q`. Additional keyword arguments
go to [`flash_attention`](OPS.md#flash_attention). A document can cross any
number of peer boundaries. For example, two workers with six rows each and
document lengths 7 and 5 both pass offsets `[0, 7, 12]`. Apply rotary positions
on local rows using their original document coordinates. The second worker's
positions in this example are `[6, 0, 1, 2, 3, 4]`. All peers must execute the
same collective sequence, including peers with zero supervised rows.

A row can also hold a projected visual feature. Use the decoder offsets
after visual expansion, including when a grid crosses a shard boundary.
The caller can run a frozen vision tower on the complete grids on each
worker and inject the features for its local rows. Keep the tower's
bidirectional patch offsets separate from the causal decoder offsets.

Q, K and V share a single all-to-all, then the local packed attention provider
processes the complete row sequence for a subset of heads. The inverse exchange
returns the result in local row order. The group must divide the query heads.
Whole KV groups stay together when the group divides the KV head count. If
the KV head count divides a larger group, only the participating query owners
receive each KV head and autograd sums the gradients from its copies.

For other sequence mixers, use the same group and keyword arguments
`size=P, name="context"` with the following functions.

| Function | Local input | Local result |
| --- | --- | --- |
| `rows_to_heads` | `[T/P, H, D]` | `[T, H/P, D]` |
| `heads_to_rows` | `[T, H/P, D]` | `[T/P, H, D]` |
| `exchange_projections` | Sequence of `[T/P, C_i]` matrices | `[T, sum(C_i/P)]` in projection order |

These exchanges require `P > 1` and evenly divisible axes. For recurrent
layers, align projection slices with whole heads, then run convolution and
recurrence on the full document lengths before returning rows. Use
`head_slice(weight, rank, size=P)` for small per-head parameters. It selects
the worker's channels and returns a full-shaped parameter gradient.

For attention with local queries, keep the same group and row ownership.

| Function | Result and gradient |
| --- | --- |
| `gather_rows(x, size=P, name="context")` | Concatenates equal row shards along axis zero. Its backward sums contributions and returns each row to its original worker. |
| `preceding_rows(x, rank, count, size=P, name="context")` | Returns the previous `count` physical rows, padded with zeros at the start of the pack. Sends a suffix to the next rank when it fits one shard. Its backward sends gradients in reverse. |

Pass the group-local `rank` as a one-element device tensor. Use document
positions to reset history within a pack. For a causal window of width
`W` including self, prepend up to `W - 1` preceding rows to K and V.
The relative attention kernels infer the prefix from the extra key rows.
Queries, relative features, sink logits and positions remain local.
`row_collective_cost` estimates the traffic and staging bytes of a row
gather or its reduce-scatter adjoint.

`sum_statistics` reduces detached statistics only. Learnable terms must carry
their own gradient path. The dispatcher operations are registered by
`mlops.bootstrap`. Fake tracing requires no active communicator.
`exchange_cost` describes one exchange, including any contiguous input copy
and peer traffic. Include surrounding pack, unpack and attention storage
separately when comparing implementations.

### Kimi Delta Attention on local rows

For 128-wide KDA heads, keep projections on their original workers. Call
`recurrent_convolution(q, k, v, weight, cumulative, rank, size=P, name="context")`
on three local projection matrices. Supply global cumulative document
boundaries and the group-local rank on the same device. The result is
`(projections, local_cu, chunks, edges)`. The convolution exchanges its
preceding taps and masks history outside the document. Reshape the three
projections to local `[rows, heads, 128]` tensors and apply the model's
Q/K normalization. Then call
`context_kda(q, k, v, g, beta, local_cu, chunks, edges, size=P, name="context")`.
Use FP32 log decay `g` and one `beta` per row and head. Output rows stay local.

Each rank summarizes the last local document as an affine state transition.
The group gathers those transitions, and each worker composes only the ones
that reach its first document. Backward reverses the operation. The device
metadata permits repeated boundaries and different document layouts between
graph replays. Keep the returned local metadata together for each invocation.

The transition per rank is a pair of FP32 matrices per head. With `H` heads
of width `D`, each pass gathers `8 * P * H * D * D` bytes per worker
including the local contribution. Forward saves one incoming state of
`4 * H * D * D` bytes per worker. Both sizes are independent of the number
of documents. The usual KDA chunk scratch and retained activations still
scale with local tokens and reserved chunk capacity.

`context_kda` uses the FLA-based forward path to accept an incoming
recurrent state. On Hopper, both cuLA selections use cuLA's WY backward
kernel in this path. A standalone `kimi_delta_attention` call can instead
use cuLA's native forward. To compare against a standalone call with the
same forward algorithm, select `cula.kimi_delta_attention.sm90` for both
calls on supported Hopper installations. State composition and gradient
reductions can still differ in floating-point order.

## Routing and expert activation

`sigmoid_topk(logits, correction_bias, top_k, *, groups=1,
selected_groups=1, scale=2.5, normalize=True)` returns selected IDs and
combination weights. The caller supplies FP32 logits from an FP32 projection.
Correction bias changes selection only. Weight gradients
flow through unbiased sigmoid scores; discrete selection is detached.

`swiglu(gate, up, *, limit=None)` and
`packed_swiglu(packed, *, limit=None)` use the existing activation APIs.
With a finite positive limit, the gate is clipped above that limit and the up
projection is clipped to `[-limit, limit]`. The default `None` leaves both
unchanged. Clipping and its gradient masks run within the existing Triton kernels;
there is no separate clipped operation or full-size temporary. Both semantic and
explicit calls accept the option. Packed inputs support arbitrary leading dimensions.

## Hyper-connections

`mhc_pre(streams, projection, bias, scale, ...)` includes RMS normalization,
FP32 coefficient projection, gates, Sinkhorn and branch-input collapse.
It returns `(post, mixing, branch_input)`. `mhc_combine(branch, streams,
post, mixing, coefficient_precision="fp32")` includes residual mixing,
branch expansion and addition. The attention/MLP sits between these two
provider-dispatched operations. The native reference is decomposable;
optimized custom operations expose their saved inputs and backward to autograd.

FP32 coefficients/accumulation are the default. Activations stay BF16 in
optimized post kernels, without full FP32 activation copies. The explicit
`coefficient_precision="activation"` option preserves the GLM HF reference's
coefficient rounding. TileKernels' optional SM90/SM100 providers fuse Sinkhorn
and the full post forward/backward; DeepGEMM additionally offers fused full
preprocessing through the same interface. The latter uses TF32 projection with
FP32 accumulation/coefficient outputs and avoids the full FP32 normalized
activation in forward. Builtin and native fallbacks remain.
See [the operation contracts](OPS.md#hyper-connections) for shapes and dispatch
IDs. Projection ownership remains in the model; externally composed projections
can still use `mhc_normalize_streams` and `mhc_coefficients`.

## KDA

`kimi_delta_attention(q, k, v, g, beta, cumulative, chunks)` uses packed
`[T,H,D]` Q/K/V. Q/K are already L2-normalized. `g` contains FP32 per-channel
log decay; `beta` contains per-head input gates. The model computes these
from its projections through `kda_decay` and sigmoid.

Metadata is caller-owned CUDA data:

- `cumulative`: integer sequence boundaries, including 0 and T.
- `chunks`: two integer columns `(sequence_index, chunk_index_in_sequence)`
  for chunks of 64 tokens, ordered by sequence and then chunk.
- Unlike MLOps' single-sequence empty sentinel, this operation
  always receives explicit boundaries/chunks, including for one sequence.

The implemented scope is equal query/value head counts, zero initial recurrent
state, no returned final state, and bounded negative decay. Q/K/V use
BF16 or FP16. BF16 is the full-block validated recipe. More permissive FLA
features are not silently advertised by this wrapper.

`gated_rms_norm(x, gate, weight, eps=..., activation="sigmoid")` uses
the existing gated normalization API and FLA fused forward/backward. The default
is `activation="silu"`. Both choices compute the norm
and gate in FP32, then cast the result to the input dtype.

The optional Hopper provider
`cula.kimi_delta_attention.sm90` (priority 110) uses cuLA's CuTe/WGMMA fused WY backward
stage with the same FLA forward, intra-chunk and state stages. It accepts
BF16 Q/K/V, D=128 and BF16/FP32 beta on SM90. It preserves the explicit VJP
interface and computes metadata per call. Install the pinned cuLA checkout
with `CULA_SOURCE=/path/to/cuLA bash scripts/setup_cula_sm90.sh`, then select
it with `MLOPS_IMPLEMENTATIONS=kimi_delta_attention=cula.kimi_delta_attention.sm90`.
The adapter directly imports the Hopper kernel, avoiding cuLA's unrelated
SM100 private-MLIR imports and incompatible convenience-wrapper FLA calls.
The higher-priority `cula.kimi_delta_attention.sm90.recompute` (priority 120)
uses native C++ forward and the same backward, rebuilding Aqk/Akk inside backward.
Its forward custom op returns the output, FP32 prefix gates, and two empty
residual placeholders. Registered autograd saves Q/K/V, beta, prefix gates and sequence/chunk metadata;
the original decay tensor is not retained solely for its known FP32 dtype. It never retains hidden tensor
state. Both paths expose matching explicit forward/backward entrypoints and fake
implementations for full-graph compilation. Native forward requires the SM90
extension; absent it, dispatch uses the WY-only provider, then fast FLA (priority
100) if cuLA or the supported geometry is unavailable. IEEE is priority 90 and
must be explicitly selected. The indexer is non-differentiable.

At 32K/B1/H64/D128 on H100, native forward plus recomputed backward costs
28.90 ms versus 27.96 ms for FLA forward plus cuLA backward, but reduces forward
incremental peak allocated memory from 5.37 GB to 1.61 GB and retained matrices
by 512 MiB. Both cuLA adapters also avoid retaining the original FP32 decay
tensor (another 1 GiB at this shape), which backward does not read. At B2/B4
the native path is about 7% faster. This motivates the native provider's
default priority; the WY-only provider remains an override.

The main `setup.sh` builds cuLA on Hopper unless `--no-cula` is given.
Use `setup_cula_sm90.sh wy-only` to skip the native extension, or `--python PATH`
to target an existing environment. The helper clones the pinned revision under
`MLOPS_BUILD_DIR` (default `~/.cache/mlops/build`); `CULA_SOURCE` or `--source`
selects an existing checkout. Both providers
are validated with CuTe 4.7.1. They accept SM90 alone, so SM100 dispatch uses
FLA.

## Pooled indexing

`pooled_topk(q, key, gates, head_weights, position_bias,
boundaries, *, top_k=2048, context="")` returns fixed-size INT32 `[T,top_k+pool_size-1]`
selected indices, padded with -1.

- With a named `context` group, pass local Q and head weights plus global
  keys, gates and CUDA boundaries. Output rows follow local Q. Indices
  address the complete KV bank. Supply these causal, document-filtered
  indices to `sparse_latent_attention` with local queries and global KV.
  Use the corresponding row counts for optional query and key RoPE tails.
- Payloads are CUDA tensors. `boundaries` is a one-dimensional INT32/INT64
  prefix sum, starting at zero and ending at T. It can be on CPU or the payload
  CUDA device. CPU boundaries are checked eagerly and must be strictly increasing.
- CUDA boundaries remain device data through compilation and CUDA graph replay.
  Their values must be nondecreasing and cover T; repeated entries represent
  empty sequence slots. Validate these values while preparing inputs on the host.
  Execution does not read them back, synchronize to inspect them, or specialize
  allocation/launch sizes on their contents. Reuse a fixed tensor shape when
  changing the number and lengths of packed sequences.
- On SM90, `cudnn.pooled_topk.sm90` has priority for BF16 Q/K, D=128,
  H in {16,32,64}, CPU boundaries and supported top-k geometry. It uses cuDNN 1.30's CuTe
  scorer and radix top-k, preserving FP32 head weights through the typed
  scorer. Pooling and index expansion use Triton.
- Scoring plus both radix work arrays are chunked within 256 MiB; the
  output index matrix is additional. No full sequence-by-sequence score
  matrix or persistent tensor cache is retained.
- CUDA boundaries and other geometries use `builtin.pooled_topk.triton`. It can
  also be selected explicitly through `MLOPS_IMPLEMENTATIONS`. With CUDA
  boundaries, complete pools use a device prefix sum and scoring uses a reusable
  workspace bounded by the token capacity. Short sequences still select every
  causal key; longer ones use the same pooled-score and incomplete-tail rules.

## Compressed blocks and grouped-query attention

`mlops.select_compressed_blocks(q, pooled, ends, positions, block_size, budget, *, physical_blocks=False, context="")`
accepts index queries `[B,T,Hindex,Dindex]`, pooled keys `[B,P,Dindex]`,
inclusive physical block ends `[B,P]` and document-relative token positions
`[B,T]`. Positions restart at zero for each packed document. A negative end
marks an unused pool. The token budget must be a positive multiple of the
block size.

Set `physical_blocks=True` for the layout returned by
`mlops.qwen4.compress_keys`. Column `j` must be empty or have its end
between `j * block_size` inclusive and `(j + 1) * block_size` exclusive.
This promise lets CUDA skip future columns without a device synchronization.
Leave it disabled for reordered or arbitrary pools.

For each query, the selector sums the positive parts of its per-head dot
products with each eligible pooled key. It returns INT32 physical starts
in descending score order, breaking ties by pool column and padding missing
winners with `-1`. The final entry gives the start of the current causal tail.
The result shape is `[B,T,min(P, budget // block_size) + 1]`.

Pass those starts to `mlops.selected_block_attention(q, k, v, starts, block_size, context="")`.
For sharded queries, supply the same named `context` group to both calls.
Pass local queries and positions, complete pools and global K/V. The
selector and attention kernels derive the absolute query offset from the
bound group rank. Their outputs have one row per local query.
The attention projections are independent of the index projections. Queries have
shape `[B,T,Hq,D]`, keys and values have shape `[B,S,Hkv,D]`, and `Hq` must
be divisible by `Hkv`. The operation applies causal attention over the selected
tokens and returns the query shape and dtype. Autograd supplies gradients for
queries, keys and values. With context parallelism, `S` is the full sequence
length and `T` is the local query count. Otherwise `S = T`. The selector
returns integer indices. On long SM90 inputs, backward can reorder selected
keys within each query for locality. This preserves the forward results and
can change gradient rounding. See [CUDA kernels and workspace](KERNELS.md#compressed-block-selection-and-grouped-query-attention).

## Sparse attention and MLA

`sparse_latent_attention(q, kv, indices, *, scale, q_rope=None, k_rope=None)` expects
BF16 `q[T,H,L]`, shared `kv[T,L]`, and integer `indices[T,K]`.
Heads must be divisible by 16; supported latent widths are 64/128/256/512.
Each row must contain at least one valid key. Valid indices must be unique,
causal, and confined to the query's sequence; padding is -1. The indexer
provides these content guarantees. Static shape/dtype errors fail at the
entrypoint; inspecting GPU index contents would require additional validation.

On SM90, `builtin.sparse_latent_attention.hopper` (priority 110) serves
512-wide latents with heads in multiples of 64 when TileLang and cuDNN
Frontend's DSA module import. Its forward is FlashMLA's sparse prefill kernel
when `scripts/setup_flashmla.sh` has installed it, else TileLang's pipelined
forward; its backward is cuDNN Frontend's SM90 sparse-attention backward.
Other devices and shapes use `builtin.sparse_latent_attention.tilelang`
(priority 100).

Supplying both already-rotated positional tails, `q_rope[T,H,64]` and
`k_rope[T,64]`, adds their dot product to the scores before applying `scale`.
They must share Q's BF16 dtype and device. Values and outputs keep latent width
L. Autograd returns gradients for Q, the combined latent KV, and both positional
tails. This variant uses `builtin.sparse_latent_attention.rope.tilelang`, or
`builtin.sparse_latent_attention.rope.hopper` where the Hopper provider
applies, and the same selected-key constraints; the caller owns RoPE angles
and packed positions.

`sparse_mla(query, latent, key_projection, value_projection, indices,
*, scale)` composes MLA projection absorption with the sparse core. Projections remain
caller-owned tensors and can be supplied by ordinary linear layers or LoRA. Projection shapes are
`[H,Dqk,L]` and `[H,Dv,L]`. The attention scale must use the original
query/key width (usually `Dqk**-0.5`), not latent width.

Projection absorption is algebraically equivalent to expanded K/V but changes
intermediate BF16 rounding. Tests compare values and all four input/weight
gradients numerically. Sparse backward accumulates shared-KV contributions
with FP32 atomics; bitwise deterministic results are not promised.

## Precision

| Operation | Arithmetic and output precision |
|---|---|
| Sigmoid router | Requires FP32 logits; the correction bias is promoted to FP32; scores and combination weights stay FP32 |
| KDA inputs | BF16/FP16 Q/K/V, FP32 log decay; beta may be BF16, FP16 or FP32 |
| KDA decay transform | Casts projected gates and decay parameters to FP32 for exponential and sigmoid arithmetic |
| Gated RMSNorm | FP32 normalization and SiLU/sigmoid gate; output casts to the input dtype |
| mHC coefficients | FP32 outputs/accumulation; native FP32 or DeepGEMM TF32 projection; checkpoint parameter storage is unchanged |
| mHC residual mixing | FP32 coefficients/accumulation by default; optional activation-precision coefficient rounding |
| Pooled indexer | FP32 pooling softmax and scoring; pooled keys retain the key dtype |
| Sparse latent attention | BF16 Q/KV; FP32 logits, softmax, output accumulation, LSE and shared-KV gradient accumulation |
| SwiGLU with clipping | Preserves activation-dtype rounding at clamp/SiLU boundaries; fused kernels use FP32 intermediates |

Externally composed FP32 router/mHC projections should disable autocast
around the caller's linear operation. Casting an already rounded BF16 projection
does not recover that accuracy. The DeepGEMM mHC provider explicitly selects
TF32 projection with FP32 outputs and accumulation; it also disables ambient
autocast. The operations accept explicit parameters;
the caller owns their storage dtypes. Upstream convolution/projection weights
are not parameters of the attention operations. A model's checkpoint dtype
policy belongs in its model definition and loader.
See `tests/operations/test_precision.py` and `tests/operations/test_kda_block.py`
for full-training and external-LoRA composition.

KDA uses FLA's chunked training algorithm with `safe_gate=True` in both
directions. The caller supplies log-decays bounded in [-5, 0]. The retained
intra-chunk FLA kernels use FLA's fast dot precision by default (TF32 on
Hopper). Strict IEEE intra-chunk dots are opt-in through
`MLOPS_IMPLEMENTATIONS=kimi_delta_attention=fla.kimi_delta_attention.chunk.ieee`.
The distinct implementation and custom-op IDs keep compiler artifacts separate.
IEEE reduces error in small decay-parameter gradients at strong decay, at a
measured performance cost; it is not a determinism setting. The fast path is
checked against upstream FLA, while the IEEE block fixture checks the FP32
recurrent reference without loosening its accuracy tolerance.
State-kernel launch metadata is computed per call instead of using FLA's
tensor-identity cache. This avoids retaining caller-owned views or reusing metadata
after their storage contents change; the same FLA numerical kernels are used.
Offset construction stays on the current CUDA stream, with no host read or
synchronization. Tables with up to 1,024 boundary entries use one small scan
kernel; larger tables use ordinary asynchronous CUDA tensor operations to bound
the scan's per-block resource usage. Only shapes and strides are inspected on the
host, so changing sequence lengths in the same storage does not return stale offsets.
Chunk-boundary states still use activation precision. Sparse attention uses
FP32 atomics for shared-KV gradients. Neither path promises bitwise identity
to an all-FP32 oracle or bitwise deterministic gradients.

## Validation and scope

Tests run offline against a checked-in, SHA256-verified Hugging Face source
snapshot; they do not download weights.
GPU checks are gated on CUDA/SM80+ and the particular optional dependency.
The validated GPU is an RTX 5090 (SM120), using PyTorch 2.13.0+cu130,
Triton 3.7.1, FLA/fla-core 0.5.2 and TileLang 0.1.14.

Checks cover eager/compiled outputs and gradients, operation/fake contracts,
BF16/FP16 activation cases, FP32 arithmetic under autocast, changing runtime
sequence metadata, NoPE projection absorption, mHC and full/LoRA KDA blocks.
The reference recurrence uses FP32, so tests use explicit numerical tolerances.

These are reusable operations. Whole-model checkpoint loading, model
composition, SequentialMoE integration and end-to-end training belong to their
callers. Pooled indexing has bounded-workspace Triton and SM90 cuDNN
implementations. Top-k selection need not match another implementation's
choice among tied scores, and the TileLang sparse kernels give a latent
without positional tails a zero 64-wide tail in temporary workspace.
Quantized attention projections and an indexer-training objective are not
implemented by these APIs.

## Source attribution

- cuLA commit `bee137a998f822e8fa84f26ffd7f7103a3bbdcba` supplies the optional
  SM90 fused WY backward kernel (imported, not copied).
- cuDNN Frontend 1.30.0 supplies the SM90 index scorer and radix selection,
  and the SM90 sparse-attention backward.
- FlashMLA commit `ba89a3466e9470ad08ab39738d4e7bb66989e1e7` supplies the
  optional SM90 sparse-attention forward (built from source, imported, not
  copied).
- TileKernels commit `c1cf914a82e6901c679445f872051ce44ac2cc63` and DeepGEMM
  commit `5081f8513af57e61696de4f4f04b0e707ffb503e` supply the optional
  SM90/SM100 mHC kernels (imported, not copied).
- FLA 0.5.2 supplies the KDA training algorithm. Adapted intra-chunk kernels and
  the MIT license live in `src/mlops/kernels/kda/`.
- TileLang sparse MLA forward/backward derive from commit
  `194c1b897aa5269e9a89d44c88efdf578a3df620`, with its MIT license retained in `src/mlops/kernels/sparse_mla/`.
- The independent test reference is Transformers commit
  `536ecc007387a50e77603bb5d92100e9b07514cc`, retained with its Apache-2.0
  license in `tests/operations/references/`.

Exact URLs and source hashes are recorded in
the `provenance.json` files in those two kernel directories and `tests/operations/references/manifest.json`.
Installed third-party source files are not patched.
