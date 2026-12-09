# Optimizer API

This reference documents the ordinary PyTorch optimizer façade and the
stateless tensor transitions beneath it. All update tensors are contiguous
CUDA BF16, FP16, or FP32 arrays with one common element count. Optimizer
updates are deliberately non-differentiable.

## Contents

1. [`AdamW`](#adamw)
2. [`functional_adamw`](#functional_adamw)
3. [`adamw`](#adamw-1)
4. [`adamw_`](#adamw_)
5. [`functional_master_adamw`](#functional_master_adamw)
6. [`master_adamw`](#master_adamw)
7. [`master_adamw_`](#master_adamw_)
8. [Storage surfaces](#storage-surfaces)
9. [Arithmetic semantics](#arithmetic-semantics)

## `AdamW`

**Status:** Public

```text
AdamW(
    params,
    lr: float | Tensor = 1e-3,
    betas: tuple[float | Tensor, float | Tensor] = (0.9, 0.999),
    eps: float | Tensor = 1e-8,
    weight_decay: float | Tensor = 0.01,
    amsgrad: bool = False,
    *,
    maximize: bool = False,
    foreach: bool | None = None,
    capturable: bool = False,
    differentiable: bool = False,
    fused: bool | None = None,
    gradient_dtype: dtype | "parameter" = torch.bfloat16,
    opt_state_dtype: dtype | "parameter" = torch.bfloat16,
    parameter_rounding: Literal["nearest", "stochastic"] = "nearest",
    opt_state_rounding: Literal["nearest", "stochastic"] = "nearest",
)
```

`params`, `lr`, `betas`, `eps`, `weight_decay`, `amsgrad`, `maximize`,
`foreach`, `capturable`, `differentiable`, and `fused` retain the normal
`torch.optim.AdamW` meanings, except that zero LR has the diagnostic semantics below. AMSGrad and differentiable updates are not
supported. `foreach` and `fused` are accepted as source/state-dict metadata;
choosing this class already selects the mlops implementation.

A training runtime can call `step(gradient_scale=scale, compute_weights=copies)`.
`scale` is a scalar FP32 CPU tensor. `copies` maps each master parameter to
its compute weight. With FP32 gradients and masters, the `fused_adamw` kernel
scales each gradient, updates the master and moments, and writes the rounded
dense compute weight in one launch per parameter with a host step counter.
The scale can change between calls. A zero learning rate preserves the master
and moments and refreshes any requested compute copy from its master.

### Block-scaled FP8 compute weights

`mlops.requantize_block_fp8(master)` accepts a floating matrix or a batch of
matrices with shape `[..., M, N]`. It returns E4M3 values with the same shape
and FP32 scales of shape `[..., ceil(M / 128), ceil(N / 128)]`. Each scale
is the largest absolute master value in the corresponding block divided by
448, with a floor of `1e-12`. Each encoded value is the corresponding master
value divided by its scale, clamped to the finite E4M3 range and rounded to
nearest. Edge blocks use their valid entries.

Pass a `BlockFP8Weight` in `compute_weights` to have AdamW encode its updated
master with this operation at each step. The gradient, master and moment
dtypes follow the optimizer configuration. A frozen compute weight retains
its checkpoint values and scales.

### Settings a step can change

`lr`, `betas`, `eps` and `weight_decay` are each accepted as a plain number or
as a scalar tensor, and are held in a host scalar either way -- once, where the
optimizer is built. A caller who means to change one between steps writes into
that tensor:

```python
optimizer = AdamW(parameters, lr=3e-4)
rate = optimizer.param_groups[0]["lr"]      # a host scalar
for step in schedule:
    with torch.no_grad():
        rate.fill_(step.rate)
    optimizer.step()
```

Two things follow, and both matter more under a captured step than an eager
one. The value is read where the kernel is launched, not where the update was
traced, so a captured step uses whatever was last written without being traced
again. And the scalars live on the host, so writing one copies nothing to the
device and synchronizes nothing -- the update passes the value as a launch
argument, which costs no kernel recompilation either.

They are held rather than converted per step for a reason worth stating: a
tensor made *inside* `step` would be made inside anything capturing that step
too, as an operation every parameter's update depends on. That reads as a
dependency between parameters that share nothing, and collapses a per-stage
update into a single task.

For the same reason, options are validated where they are set -- at
construction, and when a group is added -- rather than on every step: comparing
a setting held in a tensor is a branch on data a capture cannot resolve.

### Step counters

The default `capturable=False` keeps each INT64 step counter on CPU. The custom
op reads its current value at execution time and passes it as a runtime Triton
argument; it then updates the CPU counter. There is no step-tensor transfer,
GPU increment kernel, or per-step recompilation. Bias correction and stochastic
rounding use the same device arithmetic and pre-update step seed as with a CUDA
counter.
Functional and explicit-output APIs accept CPU or CUDA counters (INT64 or FP32).

`capturable=True` keeps counters on the parameter's device for CUDA graph
replay. Python does not run during replay, so a CPU counter is rejected inside
CUDA graph capture. Host hyperparameters have their capture-time values during
CUDA graph replay; ordinary `torch.compile` execution reads them on every call.
Checkpoint restore puts the counter on the device selected by the saved
`capturable` setting, independently of the moment dtype.

### Zero-learning-rate diagnostic steps

For every MLOps AdamW surface, `lr=0` runs the update kernels but preserves the
stored parameter, optional master, moments, and step counter exactly. Functional
and `out=` forms write unchanged values to their distinct outputs; in-place forms
write those same values back. This differs from PyTorch AdamW, which still advances
moments and counters at zero LR.

The rate remains a runtime argument: switching between zero and positive LR does
not specialize or recapture the update, and no Python early return skips the
optimizer work. Stochastic rounding is counter-based; keeping the counter fixed
also preserves the next real update's rounding stream. MLOps consumes no global
PyTorch RNG state for this rounding.

The optimizer class still initializes missing state to zeros on its first call.
Perform that setup before measuring diagnostic steps. `zero_lr_preserves_state=True`
lets an execution engine discover this contract without depending on MLOps.
Model buffers, model RNG, data iteration and caller-owned communication remain the
training engine's responsibility; zero LR changes only the optimizer's writes.
As with any predicated kernel, identical task structure does not guarantee identical
hardware timing. Inspect measured traces when comparing diagnostic and real updates.

### dtype policies

The two dtype policies are independent and may be set globally or in an
individual parameter-group dictionary:

| Option | Meaning | Default |
|---|---|---|
| `gradient_dtype` | dtype read by the local parameter update | BF16 |
| `opt_state_dtype` | first- and second-moment dtype | BF16 |

Optimizer moments default to BF16 independently of parameter and gradient dtype.
Set `opt_state_dtype=torch.float32` for FP32 moments, including on devices that
do not support BF16, or `torch.float16` for FP16 moments. With FP16 moments, an epsilon such as `1e-8` rounds to zero during the
optimizer's dtype-visible denominator calculation; FP32 state avoids that default
precision problem. The stateless update functions use caller-supplied state tensors
and do not change their dtype.

`"parameter"` resolves to each parameter's storage dtype. The optimizer updates
each parameter at its own dtype and keeps no other copy of it: a master copy at
another precision belongs to whatever holds the training state, which hands the
optimizer the masters as its parameters -- with `gradient_dtype="parameter"`
for masters whose gradients arrive at their dtype.

Parameter-order rounding salts are derived metadata: checkpoints omit them, and
loading reconstructs them without changing the next stochastic update.

Each parameter's standard optimizer state contains scalar `step`, `exp_avg`,
and `exp_avg_sq`. Frozen parameters and parameters without gradients are skipped.
`step()` returns the optional closure result. Updates are enqueued on the current
CUDA stream and follow the ordinary PyTorch optimizer completion convention.

Communication and state sharding belong to the caller or training engine.
`supports_flat_parameter_shards=True` declares that this coordinate-wise update can
operate on owned parameter slices. The engine supplies each slice and its
matching gradient, moments, and optional master weights; MLOps performs no
collectives and has no process-group configuration.

The exact compiler identity is `builtin.adamw.triton`.

```python
optimizer = mlops.optim.AdamW(
    model.parameters(),
    lr=3e-4,
    betas=(0.9, 0.95),
    weight_decay=0.1,
)
loss.backward()
optimizer.step()
optimizer.zero_grad(set_to_none=True)
```

### Rounding

The update computes in FP32 and rounds what it stores to the dtype that holds
it. `parameter_rounding` chooses how the parameter is rounded, and
`opt_state_rounding` how the first and
second moments are, each `"nearest"` (the default) or `"stochastic"`, globally
or per parameter group.

Stochastic rounding takes the representable neighbour on either side of the
value and picks the upper with probability equal to how far along the gap
between them the value lies, so the stored value is the computed one in
expectation. Rounded to nearest, an update smaller than half the gap to the
next value is lost every step; rounded stochastically it accumulates. This is
what lets a BF16 parameter, or BF16 moments, follow a trajectory that nearest
rounding would stall. It applies to BF16 and FP16 storage; FP32 storage holds
the computed value exactly. A value beyond the dtype's largest finite one is
rounded to nearest, and overflows as it would there.

The random bits are Philox bits counted from the step, a salt, and the
element's index, so a run is reproducible, and an update draws the same bits
eagerly and under anything capturing the step. Locally each parameter's salt
is its position among the optimizer's parameters. An external engine that
partitions these updates owns the mapping of elements to shards; changing that
mapping can change stochastic rounding draws while preserving their unbiased
rounding distribution. Salts are independent scalar CPU int64 tensors, created
with the parameter groups and read only when the kernel launches. Their values
are runtime inputs, so structurally identical updates can share compiled code
and profiling even when their salts differ. Rounding to nearest ignores the salt.
No global PyTorch RNG state is consumed; zero-LR diagnostic calls leave the step
counter unchanged, so they also leave the next real rounding draw unchanged.

Rounded stochastically, a stored value is rounded once. The
[PyTorch-compatible kernel](#arithmetic-semantics) otherwise rounds the
decayed parameter and the decayed second moment to nearest before the rest of
the update, as PyTorch's in-place primitives do; those roundings would bias
what stochastic rounding keeps.

## `functional_adamw`

```text
functional_adamw(
    parameter,
    gradient,
    exp_avg,
    exp_avg_sq,
    step,
    *,
    gradient_scale=1.0,
    lr,
    betas,
    eps,
    weight_decay,
    maximize=False,
    parameter_rounding="nearest",
    opt_state_rounding="nearest",
    rounding_salt=0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]
```

Returns new parameter, first moment, second moment, and step tensors. Inputs
are immutable. `gradient_scale` is applied in FP32 before the moment update.
`lr`, `betas`, `eps` and `weight_decay` each take a plain number or a host
scalar tensor, as described under
[Settings a step can change](#settings-a-step-can-change); the registered
operators take them as tensors, so a captured update reads them rather than
folding them in. `parameter_rounding` and `opt_state_rounding` are as described
under [Rounding](#rounding); `rounding_salt` (an integer or scalar CPU int64
tensor) picks the stream of random bits
stochastic rounding draws from, and each tensor updated at a step needs its
own.

## `adamw`

```text
adamw(
    parameter,
    gradient,
    exp_avg,
    exp_avg_sq,
    step,
    *,
    gradient_scale=1.0,
    lr,
    betas,
    eps,
    weight_decay,
    maximize=False,
    parameter_rounding="nearest",
    opt_state_rounding="nearest",
    rounding_salt=0,
    out=(out_parameter, out_exp_avg, out_exp_avg_sq, out_step),
) -> tuple[Tensor, Tensor, Tensor, Tensor]
```

Writes a parameter-as-master update to storage-disjoint caller-owned `out`
tensors. Every destination matches its corresponding source's shape, stride,
dtype, and device. The function returns the same `out` tuple.

## `adamw_`

```text
adamw_(
    parameter,
    gradient,
    exp_avg,
    exp_avg_sq,
    step,
    *,
    gradient_scale=1.0,
    lr,
    betas,
    eps,
    weight_decay,
    maximize=False,
    parameter_rounding="nearest",
    opt_state_rounding="nearest",
    rounding_salt=0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]
```

Updates a parameter-as-master, moments, and step in place without allocating
tensors. A manual caller must prove that overwriting the old state is legal.

## `functional_master_adamw`

```text
functional_master_adamw(
    parameter,
    master_parameter,
    gradient,
    exp_avg,
    exp_avg_sq,
    step,
    *,
    gradient_scale=1.0,
    lr,
    betas,
    eps,
    weight_decay,
    maximize=False,
    parameter_rounding="nearest",
    opt_state_rounding="nearest",
    rounding_salt=0,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]
```

Returns new model-parameter, master-parameter, first-moment, second-moment,
and step tensors. Inputs are immutable.

## `master_adamw`

```text
master_adamw(
    parameter,
    master_parameter,
    gradient,
    exp_avg,
    exp_avg_sq,
    step,
    *,
    gradient_scale=1.0,
    lr,
    betas,
    eps,
    weight_decay,
    maximize=False,
    parameter_rounding="nearest",
    opt_state_rounding="nearest",
    rounding_salt=0,
    out=(
        out_parameter,
        out_master_parameter,
        out_exp_avg,
        out_exp_avg_sq,
        out_step,
    ),
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]
```

Writes a distinct-master update to storage-disjoint caller-owned outputs and
returns the same `out` tuple.

## `master_adamw_`

```text
master_adamw_(
    parameter,
    master_parameter,
    gradient,
    exp_avg,
    exp_avg_sq,
    step,
    *,
    gradient_scale=1.0,
    lr,
    betas,
    eps,
    weight_decay,
    maximize=False,
    parameter_rounding="nearest",
    opt_state_rounding="nearest",
    rounding_salt=0,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]
```

Updates the model parameter, distinct master parameter, moments, and step in
place without tensor allocation.

## Storage surfaces

| Surface | Preserves old state | Destination owner | Internal output allocation |
|---|---:|---|---:|
| `functional_adamw` / `functional_master_adamw` | yes | operation | yes |
| `adamw(..., out=...)` / `master_adamw(..., out=...)` | yes | caller | no |
| `adamw_` / `master_adamw_` | no | caller/optimizer | no |

All six tensor entrypoints share the same raw Triton mathematics. Their
registered functional, destination, and mutation targets have truthful
`mutates_args` and fake implementations. They do not register autograd because
an optimizer update is a terminal state transition, not a differentiable
model operation.

## Arithmetic semantics

The registered `builtin.adamw.triton` implementation is the
PyTorch-compatible kernel. It follows the ordered tensor primitives used by
default, non-fused `torch.optim.AdamW`: decoupled weight decay, `lerp` for the
first moment, a separately rounded multiply and `addcmul` for the second
moment, dtype-visible denominator construction, and the final `addcdiv`
update. It does not retain all intermediates in FP32 across those semantic
round points.

For the package default—BF16 parameters, gradients, moments, and no distinct
master—updates from normally zero-initialized optimizer state are bitwise
identical to default/foreach PyTorch AdamW in the permanent multi-step gate.
BF16, FP16, and FP32 first and second moments are also bitwise identical when
all update tensors share that dtype.

Parameter bitwise identity is intentionally not promised for every PyTorch
mode. Default non-capturable PyTorch computes bias-correction scalars from a
host step using Python floating-point arithmetic. mlops computes them in FP32
inside the update kernel, from a step passed as a launch argument or read from
a CUDA counter, so the operation remains asynchronous and suitable for
captured/lowered execution. Rare FP16 differences and FP32 last-bit
differences can therefore remain. `fused=True`, `capturable=True`, mixed dtype
policies, gradient scaling, a distinct master, and stochastic rounding are
separate arithmetic contracts rather than bitwise-equivalence claims.

`mlops.kernels.adamw` also holds a kernel that keeps more intermediates in
FP32, `adamw_out_internal_fp32_raw` and
`adamw_master_out_internal_fp32_raw`. It is a developer-only
accuracy/performance ablation; registered operations and
`mlops.optim.AdamW` use the PyTorch-compatible kernel by default.

### FP16 parameters and FP32 state

`AdamW(parameters, gradient_dtype="parameter", opt_state_dtype=torch.float32)`
uses FP32 moments independently of FP16 parameter storage. Set FP32 explicitly
on devices without BF16 support; the package default remains BF16. Checkpoint loading
preserves the saved moment policy and values, including values that FP16 could
not represent, and caller load hooks observe the restored dtypes.

Stock `torch.optim.AdamW` has no independent optimizer-state dtype setting.
When using it with an FP16 model, keep FP32 master parameters and have AdamW
step those masters; cast the updated masters back into the model weights.
Merely replacing AdamW's FP16 moments with FP32 tensors is not supported by
its scalar, foreach, or fused updates.
