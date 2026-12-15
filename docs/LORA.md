# LoRA modules

LoRA changes selected projections during model construction. Forward definitions
stay ordinary PyTorch code. Construct the optimizer after conversion.

```python
import torch
from mlops.lora import LoRAConfig, apply_lora, parameter_report

model = apply_lora(
    model,
    LoRAConfig(rank=32, alpha=32, factor_dtype=torch.float32),
    targets=["blocks.*.attn.wq", "blocks.*.attn.wv"],
)
print(parameter_report(model))
optimizer = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
```

## Configuration and trainability

`targets` contains module-path globs. Ordinary `nn.Linear` modules become
`LoRALinear`; unsupported targets or unmatched globs raise an error.
`trainable_base` contains parameter-path globs to keep fully trainable, such as
`["embed.weight"]`. All other original parameters freeze. The returned model is
the same object unless the root itself is selected with `targets=[""]`.
Conversion preserves original Parameter identities, names, values, aliases and
training mode. It adds `lora_a` and `lora_b` state-dict entries.

Each linear computes `x @ W.T + (alpha/rank) * (x @ A.T) @ B.T`.
A is initialized randomly and B to zero, so conversion initially preserves the
base model output. No full-sized `B @ A` is formed. Rank and alpha must be
positive; factor storage dtype is configurable and defaults to FP32. Compute
uses the activation dtype. Dropout and merged inference weights are not
implemented. Save/load the ordinary full state dict after applying the same
configuration. Factor-only checkpoint export is not part of this interface.

For contiguous BF16 or FP16 projections of rank 1–32 on CUDA compute
capability 8.0 or newer, the low-rank GEMM adds the base projection before
storing its output. The kernel appears as `mlops_lora_projection_add` in
Nsight. Its backward uses the upstream gradient and saves the low-rank input
for B's gradient and the B factor for the input gradient when each is needed.

## Language-model heads

`mlops.modules.LanguageModelHead` has ordinary logits `forward` and bounded
`loss(hidden, targets, ...)` methods. Selecting it produces `LoRAHead`; both
methods then use the low-rank update. The loss calls
[`lora_head_loss`](OPS.md#lora_head_loss), omits frozen base-weight gradients,
and bounds logits workspace by processing rows in chunks. Directly reading a
head's `.weight` bypasses its factors; call the module or its `.loss` method.
A pure PyTorch head built from `nn.Linear` uses `LoRALinear` and its caller's
ordinary cross-entropy loss.

## Expert projections

Architecture recipes can pass `converters={ModuleType: factory}` to
`apply_lora`. A factory receives `(existing_module, config)` and returns a
replacement preserving the architecture's call signature. It must not modify
base parameters during construction. This keeps architecture choices out of
generic conversion and execution code.

Choose the expert layout with `LoRAConfig(routed_experts=...)`.
For E experts, model width D, intermediate width H and rank R, each
adapted bank stores four tensors in this order.

| Mode | Gate/up A | Gate/up B | Down A | Down B | Trainable scalars |
| --- | --- | --- | --- | --- | ---: |
| `per_expert` (default) | `[E,R,D]` | `[E,2H,R]` | `[E,R,H]` | `[E,D,R]` | `E R (2D + 3H)` |
| `shared_outer` | `[1,2R,D]` | `[E,2H,R]` | `[E,R,H]` | `[1,D,R]` | `3R (D + EH)` |

Use `mlops.lora.experts.factor_shapes` to allocate the factors. The
`expert_lora` call infers the layout from those shapes and validates
the full set. With `none` the model skips adapter registration and calls
the base MoE directly. All three modes leave the choice of which dense
modules to adapt to the caller.

The shared layout packs two independent input projections in gate/up A.
The builtin and SonicMoE paths compute these once per token. Each selected
expert applies its gate B to the gate features and its up B to the up
features. A paired grouped GEMM reads the two feature sets separately.
For large batches on Hopper, SonicMoE can instead run a single Quack
grouped GEMM with alternating rows `[B_gate, 0]` and `[0, B_up]`. The
zeros prevent cross terms. Backward uses the same layout for input
gradients and extracts the two trainable blocks of the B gradient.

This optimization requires a physical rank of 32, at least 256 routed
rows per expert on average and a padded buffer of at most 64 MiB at
FP32 precision. The padding is temporary. Parameter, optimizer state
and checkpoint shapes stay unchanged.

For down, the route-weighted sum of rank vectors precedes the common B
projection, avoiding a second `[tokens × top_k, D]` adapter output. Backward sums
cotangents over all routes for the common factors. The frozen base still
provides input gradients.

For dense layers that pack several projections, a module can declare
`lora_splits` as its output widths. With `split_projections=True` the
module packs an independent A per part and applies only the matching B
rows. The default retains the original single input projection.

Both compositions form the router's logits through `mlops.kernels.router`,
as every `moe` implementation does: operands at the activation's dtype, fp32
sums and logits, the router weight's gradient at its own dtype. Routing and
its statistics are `mlops.moe`'s too: `routing_mode` is a softmax mode or
`sigmoid_noaux_tc` with its correction `router_bias` (selection only, no
gradient), `n_group`/`topk_group` and `routed_scaling`, the latter's balance
statistic taken per sequence of `lengths`; `swiglu_limit` clamps every
expert's SwiGLU as `mlops.moe`'s does (see [OPS.md](OPS.md#moe)). With zero
`B` factors, `expert_lora` computes what `mlops.moe` computes.
`expert_lora(..., implementation=)` takes the SonicMoE path
(`providers/sonicmoe/lora.py`) where it applies -- a Hopper or Blackwell GPU
with the `quack` and `sonicmoe` extras -- and the builtin grouped GEMMs
elsewhere; `"builtin"` or `"sonicmoe"` force one. On the default per-expert SonicMoE path the
routed rows are never materialized: the GEMMs gather them from the token rows
and the [fixed route reduction](sonicmoe-autotuning.md#route-reduction) sums
them back. The up projection adds the LoRA
term before SwiGLU inside Quack's gated GEMM, the down projection adds its
term inside its GEMM, each backward accumulates the LoRA branch into the base
row gradient in place, one row pass over the interleaved pre-activation gives
the score gradient, the pre-activation gradient and the scaled activation,
the activation itself is not saved, and the LoRA scale is folded into the
small `B` factors. `compute_precision` means what it means
for `mlops.moe` (see [OPS.md](OPS.md)): a frozen base held as
`QuackFP8Weight` or `BlockFP8Weight` containers, as loaded from an FP8
checkpoint, can run both projections and their row gradients in FP8. The
builtin grouped path uses native block-scaled products on SM89 and newer
and tiled BF16 products on older CUDA GPUs. Adapter projections follow
the model activation dtype.

The separate [expert-parallel modules](EXPERT_PARALLEL.md) provide
`QuackMoELoRA` and `TEMoELoRA` with their own communication and factor-precision
configuration. They are not converted automatically by `apply_lora`.

## Memory and performance

LoRA removes frozen-parameter gradients and optimizer states. It does not remove
the frozen weights or the input-gradient matrix multiplies through them. It
also adds low-rank projections and their activations. For BF16 base weights,
FP32 factors/gradients and FP32 AdamW moments, with no master parameters, the
weight, gradient and optimizer tensor accounting is approximately:

- Full training: `14 * P` bytes (2 weight + 4 gradient + 8 moments).
- LoRA: `2 * P + 16 * L` bytes, where L is the factor count.

This counts all parameter gradients before a planner shortens their lifetimes;
it is not a measured simultaneous host or device peak. It excludes buffers,
temporary activations, allocator reserves, and scalar optimizer counters.
Saved/recomputed task workspaces and host RSS must still be measured. A large trainable-count reduction is not a proportional reduction
in forward compute or total task inputs. Optimizer parameter filtering and
frozen-weight gradient elision are tested separately.
