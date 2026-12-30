# Expert-parallel MoE layers

`mlops.expert_parallel` provides four ordinary PyTorch modules. The caller owns
the process group, compute device, communication buffers, optimizer and training
loop. These modules have no planning, spilling or trainer dependency.

| Module | Expert computation | Trainable state |
| --- | --- | --- |
| `QuackMoE` | Quack GEMMs, MLOps routing and MoonEP transport | Router, routed experts and optional shared expert |
| `QuackMoELoRA` | Quack computation with independent or shared outer factors | LoRA factors only |
| `TEMoE` | Transformer Engine grouped GEMMs; MoonEP transport | Router, routed experts and optional shared expert |
| `TEMoELoRA` | Same Transformer Engine computation with low-rank factors | LoRA factors only |

## Installation

The tested stack uses Python 3.12, PyTorch 2.13 (CUDA 13), Triton 3.7.1 and
H100/SM90. Optional GPU dependencies are not part of the default MLOps
installation or its `providers` extra. Select the intended Python environment:

```bash
./scripts/setup_expert_parallel.sh --backend quack --python /path/to/python
# Or --backend te / --backend both.
```

For TE, this same command handles the CUDA setup automatically:

- Finds a complete CUDA toolkit matching the tested cuBLAS 13.6 runtime, including
  CUDA installations outside the current `PATH`.
- If none exists, downloads NVIDIA's CUDA 13.3.1 compiler/header/library wheels
  into `<python-prefix>/share/mlops/cuda/13.3.1`; no administrator access is needed.
- Builds the pinned TE extension with that toolkit and discovers the selected
  environment's cuDNN/NCCL headers.
- Installs cuBLAS 13.6.0.2 in that Python environment, so Torch and TE load the
  compatible runtime without shell library-path settings.
- Checks the loaded library and grouped-GEMM entry point in a fresh Python
  process with CUDA/library-path overrides removed. Rebuilds an incompatible
  cached TE extension automatically.

Users do not need to set `CUDA_HOME`, `PATH` or `LD_LIBRARY_PATH` for these layers.
A compatible `CUDA_HOME` is still accepted for build-tool selection. Installation
requires network access and a host C++ compiler; it requires neither a visible
GPU nor system-wide CUDA changes. Run setup on a networked build/head node when
compute nodes are offline. The NVIDIA driver remains a system prerequisite.

The script installs this repository and pinned upstream Quack, SonicMoE, MoonEP
and/or Transformer Engine dependencies. TE's build uses the chosen environment's
Torch installation. The optional TE stack upgrades cuBLAS beyond the exact pin
in Torch's CUDA 13.2 wheel metadata; `pip check` can report that metadata conflict.
The combination is validated by the checks below. Re-running setup restores this
runtime after another installer replaces CUDA dependencies; it does not alter
Torch's package metadata or add import-time library-loading patches.

The TE build defaults to SM90 and disables TE's separate NCCL EP backend because
these layers use MoonEP for communication. `NVTE_CUDA_ARCHS`,
`NVTE_WITH_NCCL_EP`, `MAX_JOBS` and `NVTE_BUILD_THREADS_PER_JOB` can override the
build settings. The installer supplies TE's build prerequisites before invoking
its non-isolated build. Installation does not require a visible GPU.
It also adds the selected environment's NVIDIA wheel headers to the compiler
search path, so pip-installed cuDNN/NCCL need no system-wide installation.

MoonEP's pinned upstream metadata requires Cutlass DSL 4.4.2, whereas the tested
Quack stack requires 4.7.1. The setup script installs DSL 4.7.1 and installs
MoonEP with `--no-deps`; installed MoonEP source remains unchanged. `pip check`
reports this known metadata mismatch. The `ep-quack` extra (the `sonicmoe`
provider extra, which brings Quack, plus Triton) and `ep-te` install the
backend libraries; MoonEP must also be installed by the script above.

Small, source-checked compatibility patches are isolated in this package's
`_compat/` and, for Quack, in `mlops/quack_runtime/` (shared with the
SonicMoE provider):
MoonEP singleton support, local duplicate handling, its planner compiler fix, Quack's
one-stage SM90 pipeline correction, its
extended autotuning candidates, and its tuning sweeps, which bound rotation
copies, preserve only the operands a candidate can overwrite and, under a
device allocator that replaces PyTorch's own, time candidates eagerly without a
CUDA graph and keep their winners out of the disk cache. They apply in memory
and never edit dependency files. Unsupported dependency revisions produce
explicit errors.

For DSL 4.7.1, the MoonEP planner alone uses PTXAS optimization level 2.
The default level produces an illegal address in stock MoonEP for configurations
including EP2, E192, top-k 4 and 65,536 tokens/rank. Communication kernels and
Quack/TE computation retain their usual compiler settings. The fix applies
automatically when constructing a buffer or loading either implementation;
applications do not need environment variables or modified MoonEP installations.

MoonEP expands duplicate rows after dispatch and sums them before combine.
These two local kernels use ordinary CUDA launches. Each block handles
independent groups of rows, so it can start while NCCL occupies other SMs.
The local grid size still follows MoonEP's default or `MOONEP_NUM_SMS_DEDUP`.
The cross-rank dispatch and combine kernels retain cooperative launches,
their barriers and the separate `num_comm_sms` setting.

With `overlap=True` (the default), Quack overlaps the down-projection gradient
reduction with the remaining expert GEMMs. For one chunk without a shared
expert, dispatch, expert computation and combine run in order on the caller's
stream. PyTorch can then reuse activation buffers as soon as that stream
reaches their last use. Multiple chunks and shared experts still use separate
streams for independent work.

## Basic use

Initialize one process per GPU and an NCCL group before creating buffers. Load
the selected layer after selecting its compute device. A caller that installs a
custom device allocator must install it before loading the GPU implementation.
Importing the namespace and configuration classes alone loads no GPU backend.
`QuackMoE` also supports the portable construction described below; importing
that class does not load MoonEP or create CUDA resources.

TE layers initialize their shared GEMM workspaces during construction, before
the first forward. Transformer Engine caches these by device, group count and
GEMM layout; layers reuse them rather than each owning a workspace. This keeps
persistent resources outside any individual invocation's allocation lifetime.
Include these setup allocations when budgeting device memory (approximately
96 MiB for the three cuBLAS workspaces on the tested Hopper configuration, plus
small group metadata).

```python
import torch
import torch.distributed as dist
from mlops.expert_parallel import QuackMoEConfig, create_buffer

# device and ep_group were explicitly selected/initialized by the application.
config = QuackMoEConfig(
    ep_size=dist.get_world_size(ep_group),
    num_experts=64, top_k=8, model_dim=7168, expert_hidden_dim=2048,
    compute_precision="bf16", weight_grad_dtype=torch.float32,
)
from mlops.expert_parallel import QuackMoE

buffer = create_buffer(config, tokens=32768, ep_group=ep_group)
layer = QuackMoE(config, ep_group, buffer=buffer, device=device)
try:
    x = torch.randn(32768, 7168, device=device, dtype=torch.bfloat16,
                    requires_grad=True)
    y = layer(x)
    y.backward(torch.randn_like(y))
finally:
    layer.close()
buffer.destroy()
```

### Portable Quack construction

`QuackMoE.from_resource(config, name, device="meta")` creates local parameter
geometry without a process group, MoonEP buffer, or initialized CUDA context.
Its operators retain a stable name-derived identifier. A later process can bind
that identifier to a new runtime; module parameters remain independently owned
by the caller. `QuackMoELoRA.from_resource(config, name, lora=LoRAConfig(...))`
adds independently owned factors and freezes the base. Both support BF16 and
FP8-current base storage, with BF16 factor computation and BF16/FP32 factor
gradients. Portable construction requires `tokens_per_rank`, since no buffer
fixes the token capacity. Transformer Engine uses live construction.

```python
from mlops.expert_parallel import QuackMoE, QuackMoEConfig

config = QuackMoEConfig(
    ep_size=2, num_experts=8, top_k=2, model_dim=256,
    expert_hidden_dim=128, tokens_per_rank=32, gemm_tuned=False,
)
layer = QuackMoE.from_resource(config, "layers.0.experts")
options = {"layers": [
    {"name": "layers.0.experts", "config": layer.resource_spec},
]}
```

For LoRA, use `QuackMoELoRA.from_resource` to create the layer and the same
`layer.resource_spec` when declaring its resource. This records the factor rank,
scaling and precision along with the base settings; the factory instantiates the
matching LoRA runtime. The operator checks that signature before execution.

The importable factory `mlops.expert_parallel.quack.resources:initialize` takes
keyword arguments `name`, `device`, `groups`, and `options`. `groups["exchange"]`
is the caller's resolved NCCL group. It returns an object with `close()`, creating
one shared token buffer and the named layer runtimes. The caller owns the group
and closes these resources before destroying it. All participating ranks must
initialize and close them in the same order.

Multiple layers may share this resource when their buffer geometry is compatible.
The factory creates backend scratch and compute banks, not model parameters or
optimizer state; the caller supplies and initializes parameter tensors. It also
owns replicated-parameter synchronization and gradient reduction in this mode.
Calling `layer.close()` does not destroy the separately owned resource.

This interface depends on no training engine. A training engine can serialize
the factory path, plain `options`, and logical group description, then recreate
them around build finalization, profiling or execution. Portable runtimes
require fixed GEMM policies (`gemm_tuned=False`); the factory rejects tuned
configurations. The tests exercise CPU/meta geometry, stable naming and optional
imports, plus eager and compiled GPU execution through the named resources.

`buffer_context(config, tokens, ep_group=None)` wraps `create_buffer` and destroys
the buffer on context exit. Close all borrowing layers and finish their work
before leaving that context.

`create_buffer` is a convenience function. An already-created compatible MoonEP
buffer can be passed directly. The supplied buffer fixes the local token
capacity; input shape must match that capacity. Quack supports `num_chunks` and
`num_buffers` in its configuration. A multi-buffer configuration returns a
`ChunkBufferPool`. The caller destroys it once all borrowing layers are closed.

For a stack of Quack layers sharing a token buffer, set
`share_expert_banks=True`. Matching layers then share one set of weight
publication and replica-gradient banks too. Each layer keeps its own parameters
and publishes them before both forward and backward. Saved activations and
returned gradients remain independently owned. The same option supports
QuackMoELoRA; closing one layer leaves resources used by other layers alive.
The default single-layer path keeps parameter storage in its private bank.

Use `TEMoEConfig` and `TEMoE` for Transformer Engine. TE uses one chunk,
one buffer and BF16 activation transport. Quack supports BF16 or opt-in FP8
activation transport (`activation_transport="fp8"`). Both support BF16 and
`fp8_current` expert computation. Both LoRA implementations also support
`fp8_block`; TE additionally supports it for full expert training.
MXFP8 is not exposed by these implementations.

## Configuration

Required geometry is `ep_size`, `num_experts`, `top_k`, `model_dim` and
`expert_hidden_dim`. Experts divide evenly across ranks. Routed feature and
hidden widths must be multiples of 128; top-k is at most 32.

| Option | Default | Meaning |
| --- | --- | --- |
| `compute_precision` | `"bf16"` | Routed weight/activation computation; FP8 choices are listed above |
| `weight_grad_dtype` | `torch.float32` | Returned routed/shared weight gradient dtype |
| `router_dtype` | `torch.bfloat16` | Router weight dtype (its logits come from bf16 operands with fp32 sums, see below) |
| `router_weight_grad_dtype` | `torch.float32` | Returned router gradient dtype |
| `num_shared_experts` | `0` | Shared expert count, packed into one wider BF16 MLP |
| `shared_expert_dim` | Routed hidden width | Width of each shared expert |
| `renormalize_topk` | `True` | Renormalize selected routing probabilities to sum to one |
| `token_padding` | `128` | Round each received expert's token group for GEMM alignment |
| `num_comm_sms` | `32` | MoonEP communication SM setting |
| `init_std` | `0.02` | Standard deviation of initial weights |
| `gradient_output_mode` | `"owned"` | Transfer completed gradient ownership; `"copy"` retains an explicit copy |
| `profile_ranges` | `True` | Emit layer/phase NVTX ranges |
| Quack `num_chunks`, `num_buffers` | `1`, `1` | Equal token chunks and reusable caller-owned buffers |
| Quack `activation_transport` | `"bf16"` | Optional `"fp8"` transport with FP8 expert computation |
| `share_expert_banks` | `False` | Reuse publication/reduction scratch across matching layers on the same token buffer (TE: BF16 only) |
| Quack `gemm_tuned` | `False` | Opt into autotuning instead of the fixed shape-dependent GEMM policy |
| TE `gemm_sm_margin` | `32` | SM headroom requested from Transformer Engine GEMMs |

Quack uses [dynamic tile scheduling](sonicmoe-autotuning.md#tile-assignment)
for both fixed and autotuned expert GEMMs, including LoRA. The
`gemm_tuned` setting controls tile selection. It leaves dynamic scheduling
enabled and does not change MoonEP's `num_comm_sms`.

Quack's fixed GEMM choices live in
[the expert policy](../src/mlops/kernels/quack_moe/policy.py).
The BF16 fallback uses a 256x128 cooperative, 1x2-cluster weight-gradient tile
when expected tokens per expert exceed 1024; shorter reductions keep the
128x192 ping-pong setting. Expected load is
`tokens_per_chunk * top_k / (num_experts / ep_size)`, using the supplied buffer's
capacity. This is a performance heuristic, not a routing constraint: skewed and
empty groups still work. Existing measured-shape overrides take precedence.
Selection happens at initialization without inspecting GPU routing counts;
`gemm_tuned=True` bypasses these fixed choices.

BF16/FP32 are supported gradient/router dtypes. An FP32 router requires FP32
gradients. The router's logits are formed as every MoE path here forms them
(`mlops.kernels.router`): the operands at the activation's dtype (bf16), the
sums and the logits in fp32, the weight's gradient summed in fp32 from two
bf16 pieces of the cotangent and returned at `router_weight_grad_dtype`.
`routed_logits` uses the registered `mlops_router::logits` autograd boundary.
Export keeps a packed BF16 router as a parameter; its payload is exposed only
during dispatch/lowering, preserving FP32 gradients without an FP32 weight copy.
Its backward uses `mlops_router::gradients` with the same GEMM math, keeping
FP32-output `addmm` outside Inductor's unsupported dtype-overload lowering.
Local and EP MoE use the same FP32 top-k selection and score gradient. The
router keeps each full logit during selection, resolves exact ties by ascending
expert ID, and computes probabilities in FP32. EP counts the selected IDs by
expert for MoonEP placement.

Only requested gradients are computed.
There is no layer-owned master-parameter or optimizer-state dtype.
Quack's expert GEMM and cross-rank reduction scratch is FP32 even when returned
gradients are BF16. Bank alignment applies to each rank's complete allocation,
with 128-row expert tiles; individual experts need not occupy full VMM pages.
`LoRAConfig` independently describes factor initialization, compute and gradient
precision. Full configuration definitions, including diagnostic/experimental
options, are in [Quack configuration](../src/mlops/expert_parallel/quack/config.py)
and [TE configuration](../src/mlops/expert_parallel/transformer_engine/config.py).
New callers should use the buffer's token capacity and `weight_grad_dtype`;
`tokens_per_rank` and `parameter_dtype` remain compatibility aliases, though
portable construction, which has no buffer, requires `tokens_per_rank`.

## Precision, routing and ownership

`compute_precision` selects the routed expert compute representation;
`weight_grad_dtype` selects ordinary returned expert gradients. `router_dtype`
and `router_weight_grad_dtype` configure the router separately. Shared expert
computation is BF16. `num_shared_experts` and `shared_expert_dim` control its
shape. Masters and optimizer state belong to the caller.

The layer initializes only its own expert shards. `expert_parameters()` returns
those unique weights; `replicated_parameters()` returns router/shared weights.
The MoE backward gathers contributions to each expert's home rank. Callers
reduce gradients of replicated parameters separately, once per accumulation
window; `synchronize_replicated_gradients()` provides a simple SUM helper.
Corresponding expert shards in distinct replicated EP groups need their own
replica reductions, supplied by the training system.

Call `layer(x)` for its router, or supply `expert_ids` and `routing_weights` to
compare expert computation with fixed routes. The separate
`mlops.expert_parallel.reference` module uses only PyTorch for router and expert
reference equations. It supports fixed-route output/gradient checks.

FP8 weights wrap quantized payloads and scales. BF16 compute with FP32 returned
weight gradients also uses a wrapper, separating compute storage from the logical
gradient dtype. Module moves keep that wrapper: `to` and `to_empty` at the
logical dtype give a new compute weight with a BF16 payload on the target
device, an explicit other dtype gives an ordinary tensor, and `zeros_like` and
`ones_like` give ordinary logical tensors, so optimizer state stays plain.
An external state manager must preserve
`__tensor_flatten__`/`__tensor_unflatten__` components and ordinary logical
gradients; treating the wrapper as one ordinary storage is insufficient.

These interfaces expose forward/backward computation. Quack's compute wrappers
deliberately reject ordinary in-place optimizer arithmetic: the caller must
update its master values and publish the compute representation. For ordinary
BF16 parameter tensors, choose `weight_grad_dtype=torch.bfloat16` (or
`LoRAConfig(gradient_dtype=torch.bfloat16)` for the trainable factors). The GPU
checks below validate computation and returned gradients, not arbitrary
optimizer implementations.

### Replaying ordered expert operations

Quack registers the full, shared-expert and LoRA forward overloads,
including their physical tensor variants, with
`replayable_ordered_forward = True`. They stay ordered PyTorch operations.
A training compiler may regenerate the dispatched rows and gate/up
preactivations inside backward while retaining the original route choices.
Replay repeats communication. Every rank must participate in the same
order with the same local inputs, routes and pre-update parameters as in
forward. Providers must finish using the shared communication buffers
before another call reuses them. Backward writes gradients and has no
replay declaration.

### Optimizer publication

FP8 parameters also support optimizer publication through
`compute_weight.copy_(dense_master)`. Dense masters are owned by the caller's
optimizer, and `dense_master.copy_(compute_weight)` initializes them from the
compute representation. For Quack's `fp8_current`, the functional
`mlops_ep::quack_quantize_weight` operation returns both orientations and
their independent scale vectors. Its fake implementation supplies the output
metadata during full-graph compilation. On CUDA the row and transposing
Triton kernels process the bank. A single matrix uses an expert axis of
size one. TE weight quantizers expose a mutating custom operation over
their payloads and scales and call TE's GPU quantization. The CPU path
supports checkpoint restoration. Publication happens in the
optimizer update, outside the MoE forward/backward definition.

The implementation exposes ordinary component tensors through PyTorch's tensor
flatten/unflatten protocol. Integrations must account for all components and
preserve the logical parameter gradient, rather than differentiating integer
payloads as separate parameters.

## LoRA

```python
from mlops.expert_parallel import LoRAConfig, QuackMoELoRA

layer = QuackMoELoRA(
    config, ep_group, buffer=buffer, device=device,
    lora=LoRAConfig(rank=32, alpha=32, compute_dtype=torch.bfloat16,
                    gradient_dtype=torch.float32),
)
trainable = list(layer.lora_parameters())
```

`TEMoELoRA` takes the same arguments with a `TEMoEConfig`. Both freeze the router,
shared expert and original routed weights. By default (`routed_experts="per_expert"`) each expert has a joint
gate/up projection and a separate down projection. Rank must be a multiple
of 16 for active adapters. Both backends support BF16 factor computation
with BF16 or FP32 gradients. The default rank and alpha are 32.

Quack also supports `routed_experts="shared_outer"`. Its [four LoRA
tensors](LORA.md#expert-projections) have the same logical shapes as the
local layout. The expert dimension of gate/up B and down A is split
over the EP group. Gate/up B rows use adjacent gate and up channels.
MoonEP copies and reduces only these expert-indexed factors. Gate/up A
and down B stay replicated with a leading dimension of one. Each rank
accumulates its contributions to these factors in FP32. The training
runtime reduces the replicas once per update.

With BF16 and unclamped SwiGLU, the shared-outer gate/up GEMM adds the
scaled adapter to its FP32 accumulator. SwiGLU reads that sum before the
preactivation is saved in BF16 for backward. This preserves small adapter
contributions and matches the rounding point in the local SonicMoE path.

For BF16 shared-outer LoRA with rank at most the model width, the rank
that owns a token gathers each unweighted down-projection row from
MoonEP's mapped buffer. It multiplies by the original routing scores and
sums in FP32 before storing one BF16 vector per token. The local and mapped
paths [group the routes identically](sonicmoe-autotuning.md#route-reduction)
for this sum and for the input gradient in backward. The same buffer
then carries the rank vectors for the shared down B projection. Applying
B once per token avoids a separate full-width adapter update on each
expert row. This sends more rows over NVLink when several experts for a
token run on the same GPU, but avoids rounding weighted rows and per-GPU
partial sums to BF16. The other layouts and precisions keep MoonEP's
ordinary combine.

In backward, the two gate/up rank vectors fit the same communication
slot when twice the adapter rank is at most the expert input width.
The token owner sums input gradients in FP32, then applies shared A
once per token. The SwiGLU derivative already includes the routing
score. Each routing score receives its own gradient, including when
several experts for that token ran on one GPU.

When these vectors fit and activations travel in BF16, the token owner
also computes both shared factor gradients. Forward retains a reference
to the token input and saves one reduced BF16 rank vector per token for
the down B gradient. At 32,768 tokens and rank 32 the latter uses 2 MiB.
Keeping the input live can also affect the plan. Other cases accumulate
the shared gradients on the GPUs that compute the expert rows.

**Rebuild, remeasure and replan existing BF16 shared-outer EP workloads.**
The saved tensors and allocation sequence changed. Different reduction
orders for expert-specific parameters, kernel choices and optimizer
rounding can still change later routing decisions across layouts.

For standalone training call `layer.synchronize_replicated_gradients()`
once after accumulating all microbatches and before updating weights.
For portable layers the caller initializes the replicas consistently and
reduces their gradients once. LocalMotion handles this automatically.
Quack's `routed_experts="none"` keeps the routed bank frozen without
allocating LoRA factors, for training other parts of the model.

Quack LoRA accepts `QuackMoEConfig(swiglu_limit=10.0, ...)` for models with
clamped SwiGLU. The default `None` leaves it unclamped. A positive finite limit
caps the gate from above and clips the up projection to `[-limit, limit]`,
after adding the LoRA contribution and before activation. Clipped values have
zero derivative; values exactly at the boundary pass their gradients. The same
limit applies to routed and shared experts in BF16, `fp8_current` and `fp8_block`.
It is included in named-resource signatures. Full-training Quack layers and TE
do not currently accept this option.

For block-scaled FP8 checkpoints on Hopper, `QuackMoE` and `QuackMoELoRA`
accept `compute_precision="fp8_block"`. Each expert matrix stores one E4M3
payload and FP32 scales for its 128×128 blocks. The same weight supports the
forward projection and its input gradient. Set `block_activation_group_size=128`
for dynamic E4M3 activation scales along each group of 128 input features. The
default uses one scale per row. Each rank computes the scales on the rows it
receives for its GEMM. Activation transport has its own precision setting.

The block base stores all gate rows followed by all up rows, preserving the
checkpoint's scale coordinates. The projection kernels write adjacent gate/up
activation columns for SwiGLU. Routed LoRA B factors use that same adjacent
order. Full expert training computes weight gradients with BF16 grouped
products and FP32 accumulation in checkpoint order. The optimizer can publish a
new block payload and new scales from its master using `requantize_block_fp8`.
These kernels use fixed GEMM policies.

## Package organization

All implementation code lives in `src/mlops/expert_parallel/`:

| Directory / file | Responsibility |
| --- | --- |
| `__init__.py`, `buffers.py` | Public exports and caller-owned communication buffer construction |
| `quack/` | Quack layer, operators, routing, compute-weight representations and named runtime resources; its `experts/` and `kernels/` modules are import aliases of `mlops.kernels.quack_moe`, which holds the local expert math |
| `quack/pipeline/` | Chunk scheduling, buffer resources, transport and BF16/FP8 execution |
| `transformer_engine/` | TE layer, operators, communication and grouped expert math |
| Each backend's `lora/` | LoRA layer, factor storage and forward/backward integration |
| `lora.py`, `parameters.py`, `kernels/` | Shared LoRA configuration, BF16 compute weights and gradient reduction |
| `_compat/` | Isolated, source-checked MoonEP runtime patches (Quack's are in `mlops/quack_runtime/`) |
| `reference/` | Independent PyTorch routing/expert math, without optional backend imports |

Backend code owns computation; application code owns optimizers, training,
benchmarking and planning. Both implementations use the same BF16 weight
representation and gradient-reduction helper. GPU packages load lazily when a
layer class is requested. The reference and configuration APIs remain CPU-safe.

## Testing

The default run needs no optional EP libraries or GPU and skips the GPU gate:

```bash
python -m pytest -q tests/expert_parallel
```

After installation, explicitly enable the H100/SM90 gate:

```bash
python -m pytest -q -s tests/expert_parallel --run-expert-parallel \
  --ep-backend both --ep-world-size 2 --ep-output /path/to/new-results
```

The gate runs 28 model configurations plus public-API coexistence, MoonEP
planning, shared expert-bank reuse, FP8 parameter publication, FP8 group
quantizer and large-offset FP8 quantizer checks. It covers
full training and LoRA, save/recompute, BF16 and FP8-current, TE FP8-block,
single-copy Quack FP8-block full training and LoRA, 128-feature activation scaling, and
Quack's four-chunk/two-buffer path (including FP8 dispatch). LoRA checks both
eager and compiled execution. Full-training checks use compiled entrypoints.
The independent PyTorch reference uses identical expert assignments and checks
routing separately. Tests also cover skewed/empty expert groups, repeated calls,
nonzero LoRA factors, frozen weights, and configured gradients.
The large-offset quantizer check uses about 12 GiB per GPU and verifies that
matrices exceeding `2**31` elements use valid 64-bit read/write addresses.

Use `--ep-backend quack` or `te` for a single installed backend,
`--ep-world-size 1` for singleton EP, and pytest `-k` to select cases. Collection
alone never starts CUDA or distributed workers:

```bash
python -m pytest --collect-only -q tests/expert_parallel
python -m pytest -q -s tests/expert_parallel --run-expert-parallel \
  --ep-backend quack -k 'fp8_current and save and chunks4' \
  --ep-output /path/to/fp8-chunks
```

Each case starts fresh torchrun workers, prints and flushes start and completion
records, and saves `status.json`, `console.log`, per-rank worker logs and numerical
results in its own subdirectory. Existing case directories are never overwritten.
`--ep-timeout` bounds each worker group (600 seconds by default); failure or timeout
preserves its logs. An explicitly enabled gate fails clearly when dependencies,
GPU architecture or the requested device count are unavailable.

See the [test map and worker commands](../tests/expert_parallel/README.md) for
individual checks. FP8 tolerances compare against BF16 reference math; a passing
check does not imply bitwise equality. Clamped FP8 comparisons use a limit
away from the dense fixture's bulk: row quantization can move a preactivation
across a clamp boundary, making its derivative jump. Boundary tests instead
compare the same preactivation and cotangent against compiled autograd, including
the exact limits and values on both sides. CPU isolation checks block optional
backend and legacy standalone imports so validation cannot silently use an
experimental checkout.

### Shared Transformer Engine scratch

For BF16 `TEMoE`, `share_expert_banks=True` reuses the three projection
communication banks across matching layers supplied with the same MoonEP buffer.
Model parameters remain independent allocations. Each forward/backward publishes
its own weights before expert work; the banks are weakly cached by the buffer
and owned by live layers. A configuration that combines it with FP8 compute is
rejected.
