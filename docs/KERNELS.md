# Raw operation mechanics

This private directory contains low-level Torch, Triton, TileLang and CuTe DSL
mechanics. It is not a public API and contains no implementation selection,
fallback, or model state. Its only custom operators are the router GEMM's
autograd boundary (`router_op.py`, behind `router.routed_logits`) for
trace-visible MoE compositions and layers.

Rules:

- one file owns one operation or one tightly coupled subsystem;
- every tensor and policy is an explicit function argument;
- raw functions never inspect the registry or choose another backend;
- caller inputs are immutable unless a public schema truthfully declares a
  mutation (all current differentiable schemas are functional);
- local outputs and invocation-local scratch may be allocated normally;
- no tensor is cached globally; reusable tables/prepacked values are caller
  inputs or module/artifact state; and
- model and block files never import this directory.

Implementation adapters in `src/mlops/providers/<source>/` call these
functions directly and own stable custom-op targets, fake functions, and
`register_autograd`. The public explicit façade calls the same raw functions
after exact implementation resolution.

To add raw mechanics, document dtype/layout/shape assumptions in the function,
return fresh outputs, expose any VJP residual explicitly, and validate it first
through its owning implementation adapter with opcheck, VJP parity, repeated
backward, immutability, and capture tests.

## Gated DeltaNet scratch lifetimes

`kernels/gated_delta_rule.py` composes the existing FLA 0.5.2 forward and backward
helpers for `linear_attention`. Forward releases the private WY factors `w` and
`u` after state reconstruction, before output assembly. Backward releases `u`
after state reconstruction, then `w`, `h`, `v_new` and `dh` after their last
gradient consumer, before WY backward allocates its temporaries. The same kernels
run in the same order with the same arithmetic and FLA backend selection. These
releases change neither saved forward residuals nor caller-owned inputs. The
adapted compositions include their source attribution and MIT license.

The existing contract remains packed sequences with 64-token recurrence tiles,
zero initial state and no final-state gradient. This is internal workspace
management, independent of checkpoint retention and execution-region chunking;
it introduces no public policy or model-specific path. The provider registration
source changes with the composition, so affected saved Programs and allocation
profiles must be rebuilt and reprofiled.

For head-group execution, backward accepts strided views of the saved gate
and WY matrix. It makes the selected heads contiguous for the FLA kernels.
The packed sequence boundaries and recurrence tiles cover the full sequence
for each head group.

## Compressed block selection and grouped-query attention

`select_compressed_blocks` scores pooled, normalized keys and ranks the valid
complete blocks within each packed sequence. Equal scores prefer the earlier
physical block. Each query gets an int32 start per selected block and one
more for its causal tail.

With `physical_blocks=True`, the BF16 four-head, width-128 indexer can
skip key columns beyond each query tile's causal prefix. For aligned lengths
from 8,192 through 1,048,576 (multiples of 1,024), four-key blocks, 512
winners and int64 positions and ends, `_score_physical_blocks` reuses a
128-key tile across four 64-query products. Packed boundaries still mask
each score. `rank_physical_blocks` counts the score distribution for each
row and sorts up to 1,024 candidates in shared memory. When the cutoff bin
contains too many candidates, byte-wise radix selection finds the exact
last winning key, including its column tie breaker. No global shortlist
is needed. The FP32 score buffer takes 64 MiB at 64K and 128 MiB at 128K.
At longer lengths the limit is 128 MiB on SM86 and SM120, and 256 MiB
on SM90. On SM90 with context parallelism and more than 65,536 pooled
keys, the limit rises to 512 MiB. At 1M tokens this lets each launch
rank 512 local queries against the global key bank.

The specialized ranker uses PyTorch's NVRTC kernel loader and CUB headers
from the CUDA toolkit. Keep the toolkit available to both measurement and
execution workers. Without these headers, for arbitrary pool layouts and
for other shapes, CUDA uses `_pooled_scores_kernel` and
`_rank_compressed_blocks`. This path batches up to 1,024 queries with a
64 MiB FP32 score budget and holds at least one complete row.

Rows of up to 4,096 pooled keys with up to 2,048 requested starts fit in a
single on-chip sort. For longer rows, the kernel samples a threshold, checks
every column, and sorts the candidate list when the count proves it contains
all winners. If the sample misses the cutoff, byte-wise radix counts establish
the exact rank, including how many equal scores to keep in physical order.
For more than 2,048 requested starts, independent thread blocks find disjoint
rank intervals and use their portion of the output as scratch.

On the general path, 512-block selection at 64K uses 64 MiB of scores and 4 MiB of candidate
IDs. At 128K, the same score budget covers 512 queries and the candidate
buffer occupies 2 MiB.

`selected_block_attention` reads the grouped keys and values at the saved
physical block starts. In Nsight, `mlops_selected_block_gqa_forward` computes
online softmax with FP32 accumulators for FP16 and BF16 inputs. The selector
declares its complete result as backward state. The attention forward declares
its second output, the FP32 log-sum-exp, as backward state. Graph compilers
can also retain the attended values to eliminate forward replay.

On SM86, SM90 and SM120, long BF16 inputs with 16 query heads, two KV heads,
head width 256, four-token blocks and 513 selection slots use grouped backward
from 4,096 local queries. The usual window contains up to 2,048 queries.
On SM90, with at least 32,768 local queries, at least 131,072 global keys,
contiguous queries, contiguous INT32 starts and 32-bit query offsets,
backward uses 4,096 queries per window.

1. In a wide window with query pairing, `_order_selected_keys` sorts a
   temporary copy of each row's starts by physical address to improve
   locality. The saved starts and the forward computation keep score order.
   For contiguous INT32 starts, `pair_selected_blocks` finds pairs of blocks
   starting at `8i` and `8i + 4` in the same query. The selected slots can
   be far apart in score order. A shared-memory hash proposes candidates.
   Only reciprocal matches with the exact starts form a pair. Collisions,
   extra occurrences of repeated starts and shifted blocks remain separate.
   In wide windows, an unpaired upper half at `8i + 4` can contribute to
   lanes 4–7 of the same reduction as other queries' lower halves at `8i`.
   This step uses runtime CUDA compilation when available.
2. `_selected_gqa_backward_group_starts` indexes the records by physical
   block. Each record encodes the query and either two selection slots or
   one slot with its offset inside the block. The first member of each
   reduction job records the block number for direct lookup.
3. `_selected_gqa_backward_queries` computes dQ and packs the rounded
   probabilities and score gradients in the window's slot order. On
   SM86 and SM120, transposed products put eight query heads on the
   eight-wide side of the tensor-core instruction. On SM90, when block
   pairing is available and the per-sequence query offsets fit in INT32,
   `pair_selected_queries` combines the starts of two adjacent queries.
   The 16-row product uses eight heads per query and loads shared keys
   and values once. The queries retain separate membership, causal masks
   and normalizers even across packed document boundaries. Repeats keep
   their original multiplicities. The second query can sum its dQ terms
   in a different order, so expect small rounding differences.
4. The KV reduction combines two records at a time. A pair uses all eight
   columns of the same product. A shifted singleton contributes to four
   columns at its original offset. The original per-slot coefficients
   preserve multiplicity and causal tails. On SM90 with 16-byte aligned
   queries and output gradients, `mlops_pack_selected_kv_inputs` groups
   both operands by KV head and transposes them once per query into the
   order expected by the tensor cores. The same query can then feed
   hundreds of records without repeating the transpose.
5. In `mlops_selected_gqa_backward_kv`, four warps each handle 64 features
   of eight keys. Each job accumulates up to 128 records in FP32 before
   Hopper bulk reduction adds each 1 KiB gradient row from shared memory
   to dK or dV. Other layouts use `_selected_gqa_backward_kv` with up to
   64 records and scalar atomic adds. Different job sizes can change the
   order of FP32 accumulation.

Per batch element, the two window sizes use the following scratch for
256K keys.

| Local queries per window | Coefficients | Membership | Direct job map | Borrowed dQ for pairs | Borrowed dQ for packing |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 256.5 MiB | 4.01 MiB | 320.125 KiB | 8.25 MiB | 32 MiB |
| 4,096 | 513 MiB | 8.02 MiB | 384.25 KiB | 16.5 MiB | 64 MiB |

The job map reserves space for 64-record jobs. The 128-record path uses
a shorter prefix of the same allocation. Keeping the capacity fixed lets
existing plans handle both aligned and unaligned inputs.
These buffers are reused across windows. Pair tags and temporary key order
occupy the coefficient tile before the query pass fills it. The wide path
releases the tile before casting the accumulated dK and dV to BF16.

The SM90 query pairs use two aligned arrays of 1,056 INT32 words per pair,
including slot indices and the union length. The pair metadata borrows the
last 1,056 or 2,112 unwritten dQ rows. After dQ consumes the metadata,
packing Q and dO can reuse that storage in the last two windows' worth of
dQ rows. Each optimization checks separately
that its scratch rows lie entirely after the current window. As the window
reaches those rows, backward uses the single-query product or transposes
the original inputs in registers, as appropriate. The final windows write
all remaining dQ rows before returning.

Other start layouts and builds without runtime CUDA compilation group
individual selections. Archived grouped graphs retain their prefix search
and allocation contract. Other CUDA geometries use
`mlops_selected_block_gqa_backward`, which accumulates FP32 gradients by
query. PyTorch provides the CPU and FP32 attention path.

## Qwen4 streams and packed lexical memory

`grouped_rms_norm` normalizes the last dimension of `[..., groups, width]` using a `[groups, width]` gain. It shares the tiled RMSNorm reduction and supports zero-centered gains. With frozen zero-centered gains, compiled backward exposes the input-gradient reduction so the compiler can fuse upstream gradient sums and a downstream residual addition. Eager backward uses the tiled kernel. Trainable gains use FP32 partial reductions.

The `mlops.qwen4` API implements the decoder's feature-wise sigmoid stream mix, scalar-gated residual injection, and per-stream normalized dot product. The CUDA kernels reduce over groups or features in registers and preserve the checkpoint's activation casts. The lexical convolution fuses sequence-aware dilated depthwise taps, SiLU and residual addition. The hash kernel restarts previous-token history at EOS and packed boundaries. `compress_keys` returns pooled indexer keys, physical block ends and rotary positions in one pass over strided keys. It supports sequences that start inside a physical compression tile.

## KDA and tied-latent sparse attention

`src/mlops/kernels/kda/` contains the adapted FLA chunked algorithm, per-call
sequence metadata construction, and retained license/provenance. It does not
retain caller tensor views by identity. `src/mlops/kernels/sparse_mla/` contains
the attributed TileLang forward/backward kernels. Pooled index selection lives
in `src/mlops/kernels/pooled_indexer.py`: a Triton kernel that scores a chunk of
queries against every pooled key with the head reduction fused, and a selection
kernel that searches each query's FP32 scores for its cutoff and writes its
selection. `pooled_indexer_cudnn.py`, behind the SM90 priority provider
`cudnn.pooled_topk.sm90`, instead uses cuDNN 1.30's typed CuTe scorer
(including FP32 head weights) and radix top-k, with the combined score/radix
workspace capped at 256 MiB.

`pooled_indexer_runtime.py` supplies device-boundary pooling and index emission
around the shared Triton scorer/selector. Prefix sums and boundary searches stay
on the GPU; workspace sizes and launch geometry depend only on tensor shapes.
It supports reserved empty sequence slots and changing packing through compiled
and CUDA-graph calls. The cuDNN indexer currently consumes CPU boundaries.

FLA KDA uses fast dot precision by default; IEEE intra-chunk arithmetic is
an explicit implementation override. The optional cuLA SM90 training provider
replaces the fused WY backward stage while retaining call-local state metadata.
Its native-forward variant rebuilds intra-chunk matrices inside backward and
saves only the required prefix gates alongside caller inputs and metadata.

The shared backward composition releases its private WY factors, state and
intra-chunk matrices immediately after their final kernel consumer. This changes
allocation lifetimes without changing kernels or arithmetic; caller-owned inputs
remain valid. This is internal operator workspace management, separate from
compiler-managed execution-region chunking. The affected FLA and cuLA registration
sources have changed, so previously saved allocation profiles and executables
must be rebuilt and reprofiled before use with this implementation.

The final KDA intra-chunk gradient kernel accumulates in FP32 and stores `dQ`
and `dK` in their input dtypes: the cast happens in the store, avoiding full
FP32 output buffers and separate conversion launches.
The reverse gate scan and model gate derivative remain separate operations.

The existing SwiGLU kernels accept a compile-time clipping limit in both directions;
the default avoids the clipping branches. Gated RMSNorm threads the selected
activation into FLA's fused normalization kernels. These variations share their
existing registrations and explicit interfaces. See [ATTENTION.md](ATTENTION.md).


### mHC private kernels

`kernels/hyper_connection.py` contains four-stream mixing and fused post
forward/input-VJP/coefficient-VJP kernels. All allocations are invocation-local;
providers own custom-op registration. Post kernels read reduced-precision activations and small
FP32 coefficients, accumulate in FP32 and write reduced-precision activations;
there is no full FP32 activation workspace. The activation-coefficient option
uses the separate mixing primitive and a decomposable epilogue.
TileKernels calls are adapted in `providers/tilekernels/hyper_connection.py`.

`kernels/mhc_pre.py` provides the private projection/input-gradient kernel for
`providers/deepgemm/hyper_connection.py`. It combines the projection VJP,
squared-norm VJP and direct stream-collapse gradient without materializing
any full FP32 activation workspace. The public boundary remains `mhc_pre`.


`src/mlops/kernels/hybrid_layout.py` implements row-strided L2 normalization
and input-only packed causal-convolution/SiLU backward. These are internal
kernels of the FLA providers. The `causal_conv_silu_qkv` operation also uses
the input-gradient tile, with channel offsets and separate gradient tensors.
The convolution gradient preserves the FLA preactivation cast and sequence
resets while avoiding activation-sized scratch and unused weight gradients.

## Shared local expert math

`src/mlops/kernels/quack_moe/` owns local BF16/FP8 grouped GEMMs, clipped-SwiGLU
epilogues, row quantization/transpose, pointwise kernels and FP8 row payload
helpers. SonicMoE DP and Quack EP adapters import the same implementations.
`scale_rows.py` scales each row by its own FP32 factor and rounds once: routed
rows by their route scores, E4M3 rows by their descales. `swiglu_rows.py` also
holds the SwiGLU of a shared expert, whose gate and up projections are separate
tensors, and its gradient. The EP operators launch only these kernels and
library GEMMs and call no `torch.compile` when they run: a kernel Inductor
compiles inside an operator is outside the graph that captured the operator,
so a caller that freezes that graph's kernels cannot account for it, and every
process compiles it again.
It has no MoonEP or other communication dependency and does not select routed
experts. Group offsets, gather indices, scales and GEMM policy are explicit
caller inputs. The Quack runtime fingerprints this directory for its caches.
The private `expert_parallel/quack/experts/` and `kernels/` paths are aliases;
new kernels and callers belong here.
