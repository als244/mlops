"""Independent routed LoRA reference; imports only PyTorch.

Routing is supplied by the caller. Gate/up can use adjacent pairs (Quack) or
contiguous halves (TE), without changing the per-expert parameterization.
"""

import torch
from torch.nn import functional as F


def expert_computation_lora(
    x,
    expert_ids,
    routing_weights,
    gate_up_weight,
    down_weight,
    gate_up_a=None,
    gate_up_b=None,
    down_a=None,
    down_b=None,
    *,
    scale=1.0,
    interleaved=False,
    shared_weights=(),
    compute_dtype=torch.bfloat16,
    swiglu_limit=None,
):
    accumulation_dtype = (
        torch.float32
        if compute_dtype in (torch.bfloat16, torch.float16)
        else compute_dtype
    )
    output = torch.zeros_like(x, dtype=accumulation_dtype)
    for expert in range(gate_up_weight.shape[0]):
        token, slot = (expert_ids == expert).nonzero(as_tuple=True)
        value = x[token].to(compute_dtype)
        pre = F.linear(value, gate_up_weight[expert].to(compute_dtype))
        if gate_up_a is not None:
            shared = gate_up_a.shape[1] == 2 * gate_up_b.shape[2]
            if shared:
                z = F.linear(value, gate_up_a[0].to(compute_dtype))
                b = gate_up_b[expert].to(compute_dtype)
                pieces = (b[::2], b[1::2]) if interleaved else b.chunk(2)
                parts = [
                    F.linear(v, w) for v, w in zip(z.chunk(2, -1), pieces, strict=True)
                ]
                update = (
                    torch.stack(parts, -1).flatten(1)
                    if interleaved
                    else torch.cat(parts, -1)
                )
            else:
                z = F.linear(value, gate_up_a[expert].to(compute_dtype))
                update = F.linear(z, gate_up_b[expert].to(compute_dtype))
            pre = (
                pre.to(accumulation_dtype) + scale * update.to(accumulation_dtype)
            ).to(compute_dtype)
        gate, up = (pre[:, 0::2], pre[:, 1::2]) if interleaved else pre.chunk(2, -1)
        if swiglu_limit is not None:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(-swiglu_limit, swiglu_limit)
        h = (F.silu(gate.to(accumulation_dtype)) * up.to(accumulation_dtype)).to(
            compute_dtype
        )
        raw = F.linear(h, down_weight[expert].to(compute_dtype))
        if gate_up_a is not None:
            z = F.linear(h, down_a[expert].to(compute_dtype))
            update = F.linear(z, down_b[0 if shared else expert].to(compute_dtype))
            raw = (
                raw.to(accumulation_dtype) + scale * update.to(accumulation_dtype)
            ).to(compute_dtype)
        contribution = (
            raw.to(accumulation_dtype) * routing_weights[token, slot, None]
        ).to(compute_dtype)
        output = output.index_add(0, token, contribution.to(accumulation_dtype))
    output = output.to(compute_dtype)
    if shared_weights:
        gate = F.linear(x.to(compute_dtype), shared_weights[0].to(compute_dtype))
        up = F.linear(x.to(compute_dtype), shared_weights[1].to(compute_dtype))
        if swiglu_limit is not None:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(-swiglu_limit, swiglu_limit)
        h = (F.silu(gate.to(accumulation_dtype)) * up.to(accumulation_dtype)).to(
            compute_dtype
        )
        output = output + F.linear(h, shared_weights[2].to(compute_dtype))
    return output
