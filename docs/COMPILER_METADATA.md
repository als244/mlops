# Operator metadata for compilers

`mlops.operator_metadata` publishes provider semantics as standalone immutable records.
It depends on PyTorch and MLOps only. Constructing these declarations does not
initialize CUDA or import optional kernel packages. A compiler adapter converts
these records to its own APIs; the adapter belongs to the consuming project.

MLOps owns operator geometry, reduction semantics, destination eligibility and
kernel implementations. The caller owns checkpoint boundaries, execution
regions, independent-axis selection, chunk sizes, replay, spill placement and
memory admission. Models continue to express ordinary full tensors.

```python
from mlops.operator_metadata import (
    operator_chunking,
    sonicmoe_chunking,
    sonicmoe_gradient_accumulation,
    fla_input_layouts,
    operator_preparations,
)

# Describe providers already used by the model; these do not select dispatch.
chunks = (*operator_chunking(batch_size=2), *sonicmoe_chunking())
gradients = sonicmoe_gradient_accumulation()
layouts = fla_input_layouts()
preparations = operator_preparations()
# Pass these records to the consuming compiler's adapter.
```

## Independent axes and reductions

`COMPLETE_SEQUENCE_TARGETS` lists dispatcher targets whose outputs depend
on context across a packed sequence. A compiler must preserve that context
when partitioning the token axis. Examples include causal block selection
and n-gram indexing, both of which read tokens outside a projection chunk.

Each `OperatorChunking` contains a dispatcher target, semantic version, one entry
per output and additive-reduction positions. Changing the version must invalidate
compiled artifacts that rely on those output descriptions. The records describe semantics,
not measured workspace or permission to replay effects.

| Output entry | Meaning |
| --- | --- |
| `AxisFromInput(input_index, trailing_dims=0)` | Inherit the logical input axis, removing trailing feature dimensions before reshaping the output. |
| `FactoredAxis(dim, before=1, after=1)` | The physical dimension is ordered as `before * logical_extent * after`. |
| `ChunkLocalOutput(dim=None)` | Coordinates belong to one invocation. If set, `dim` scales with that invocation's logical extent. These values cannot escape as an ordinary full-axis tensor. |
| `None` | Shared output; when its index is in `reductions`, sum the per-invocation contributions. |

`operator_chunking(batch_size=1)` covers normalization, SwiGLU, rotary,
gated normalization, basic mHC, token routing, dispatch and grouped linear
operators. The batch factor describes flattened layouts.
A compiler must validate the declarations against its actual graph geometry.

A nonempty `OperatorChunking.destination` names an optional dispatcher
overload for code generation after differentiation. Pass a disjoint, writable,
contiguous tensor as the first argument, followed by the original arguments.
This tensor must match the first result in shape, device and dtype. A slice
with a nonzero storage offset is valid. The operator writes that result into
the slice and returns the remaining result, if any. For instance, grouped
RMSNorm writes normalized features and returns the inverse RMS. Stream mix,
residual injection LoRA projection addition and partial RoPE return nothing. Each overload
declares the write in its schema and uses the functional operator's math.
Ordinary calls and their autograd rules are unchanged.

`sonicmoe_chunking(compute_precision="bf16")` describes the base and LoRA
expert projections, including the accumulating LoRA backward overloads.
Both paths use `mlops.providers.routed_rows` for softmax routing in token order.
The operator names `mlops::lora_router_logits`, `mlops::lora_route` and
`mlops::lora_assignment_layout` predate this shared implementation. Existing
graphs can still resolve those names. Seeing one in a graph does not imply
the presence of trainable adapters.

A chunk reuses the
chosen expert IDs and scores, builds its own permutation, and restores
token order before returning output or input gradients. The base SonicMoE
up projection still computes SwiGLU in the GEMM epilogue. Its backward
and the down projection's backward produce additive weight gradients.
Use a finish rule only with the permutation created inside that loop.
The built-in grouped GEMM rules in `operator_chunking` follow the same contract.

Sum the per-expert counts and probability sums over chunks. The balancing
loss is the dot product of the normalized vectors times the expert count.
Evaluate it once, using the original number of tokens and routes. Retain
the completed histogram for its derivative. Saving sorted rows or indices
across a chunk boundary would require a segmented representation. Reject
such a cut or recompute the permutation from the saved decisions. Base
operators with per-sequence sigmoid balancing or FP8 preparation retain
their own contracts.

`compute_precision="fp8_block"` supplies five operator descriptions for frozen block-FP8
bases with BF16 activations/factors. Feature-wise activation quantization stays
within each row. FP8 components remain shared. Trainable FP8 weights,
`fp8_current`, destination fusion and expert-parallel collectives are excluded;
ordinary gradient addition remains available.

`mhc_chunking(batch_size=1)` covers fused DeepGEMM preprocessing and
TileKernels postprocessing. Preprocessing requires four BF16 streams, with
32-token and 128-hidden alignment on every invocation, including tails. Shared
projection/bias/scale gradients sum. Stream/feature splitting is not certified.

## Gradient destinations

`sonicmoe_gradient_accumulation()` returns `GradientAccumulation` records with
fresh-backward targets, accumulating replacements, eligible output positions,
a version and an FX resolver.

| Record or protocol | Fields supplied to the compiler or resolver |
| --- | --- |
| `GradientAccumulation` | `target`, `replacement`, `output_indices`, `version`, `resolve` |
| `GradientAccumulationContext` | `producer`, `destinations`, `fuse_narrow_gradient_accumulation` |
| `GradientDestination` | `output_index`, destination FX `Node`, and `operations` between producer and final gradient |
| `GradientAccumulationSelection` | Selected `output_indices` and literal replacement `keywords` |

The
resolver takes any object satisfying `GradientAccumulationContext`; it inspects tensor
metadata in `node.meta["val"]` and never edits the graph. `operations` runs from
the final gradient toward its producer, excluding tuple extraction.

The resolver returns `GradientAccumulationSelection(output_indices, keywords)` or `None`.
`contract_version` is the accumulating overload's version argument; it is not a
separate policy object. The caller invokes the replacement once with the original arguments plus
`destinations`, `output_indices`, `contract_version` and those keywords. The
schema declares destination mutation. Selected outputs refer to their supplied
destinations in the caller's graph; unselected live outputs retain their values.

The first contribution creates a gradient; later eligible products use the
existing destination as both GEMM C and D. Each product is computed once,
without a separate product allocation/add. Empty experts preserve prior sums.
Supported destinations are complete, aligned, contiguous and at the original
FP32/BF16/FP16 gradient dtype. One finite literal scale and canonical gate/up
ordering are supported. Narrow destinations require explicit
`fuse_narrow_gradient_accumulation` permission for one final epilogue cast.
Intermediate narrowing into a wider sum, cropped/padded ranks, unknown
transforms and FP8 base containers decline fusion. One ineligible output does
not disable eligible siblings. FP16 destination tests do not imply full-model
FP16 provider qualification.

The public route overload carries a static `retain_for_backward = True`
annotation. It recommends preserving backward-required expert IDs and weights
so replay does not repeat discrete selection. A consuming compiler defines
policy precedence and storage placement. The annotation changes no arithmetic.

## One-pass token heads

The built-in chunked forwards for `head_loss`, `lora_head_loss` and
`head_objective` also declare `retain_for_backward = True`. Each computes
the requested gradients while its chunk of vocabulary logits is live.
A compiler honoring this declaration keeps the returned gradients that
backward consumes. Backward scales them by the incoming loss derivative.
The logits stay local to each chunk. Replaying the forward to recover
those gradients would repeat both vocabulary projections.

## Read-only values and layouts

`fla_input_layouts()` returns nine `OperatorInputLayouts` records. Each target is
read-only; only its listed input positions are independent of the physical
input layout. The declarations cover explicit convolution, L2/gated
normalization and Gated DeltaNet. L2 backward certifies only its incoming
gradient; saved output/statistics retain their original layouts.

These facts allow a compiler to prove movement or view compaction, but do not
select either. Alias/effect/storage proofs, actual workspace measurements and
memory admission remain the caller's responsibility. Recurrence windows are
not independent, and no projection, expert or attention replay is authorized.

## Prepared implementations

`sonicmoe_preparation(cache_root=None)` returns a `KernelPreparation` for the
supported BF16 Sonic path. `operator_preparations(dtype=torch.bfloat16,
cache_root=None)` returns ordinary BF16 availability-based Sonic preparation
plus Hopper sparse-forward backend/LSE selection. Other dtypes return no
preparations. Device selection happens when a factory opens, not when a record
is constructed. Neither helper changes operator dispatch.

A record contains an importable `factory` and immutable `options`. Preparation
freezes implementations already selected by dispatch/autotuning; it is separate
from chunk geometry, retention and gradient fusion. See
[prepared kernels](PREPARED_KERNELS.md) for build/export, load/bind, compatibility
checks and resource ownership. Saved execution consumes actual operator targets
and prepared manifests; it must not need to rerun graph-construction callbacks.

## Validation

Standalone tests cover the records, unsupported fusion paths, fake/runtime
schemas, destination products, input-layout support, source/target checks and owned
module lifetimes. Compiler transformations and full training acceptance belong
in the consuming project's integration tests. GPU tests run only on hardware
supported by the provider; CPU metadata checks remain useful on every host.
