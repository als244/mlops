"""Prepare ordinary tensors for the independent PyTorch reference."""

import torch
import torch.distributed as dist

from mlops.expert_parallel.reference import expert_computation


def torch_reference(layer, x, dy, group, expert_ids, routing_weights):
    config = layer.config
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    named = dict(layer.named_parameters())
    local = [weight.detach().dequantize() for weight in layer.expert_parameters()]
    if config.compute_precision == "bf16":
        expert_names = ["gate_weight", "up_weight", "down_weight"]
    else:
        q = config.local_experts
        expert_names = [
            f"{projection}_experts.{i}"
            for projection in ("gate", "up", "down")
            for i in range(q)
        ]
        local = [torch.stack(local[i * q : (i + 1) * q]) for i in range(3)]
    global_weights = []
    for weight in local:
        parts = [torch.empty_like(weight) for _ in range(world)]
        dist.all_gather(parts, weight, group=group)
        global_weights.append(torch.cat(parts).float().requires_grad_())
    names = [
        name for name in named if name not in expert_names and name != "router_weight"
    ]
    plain = {
        name: named[name].detach().dequantize().clone().requires_grad_()
        for name in names
    }
    assert all(type(t) is torch.Tensor for t in [*global_weights, *plain.values()])
    value = x.detach().clone().requires_grad_()
    shared = tuple(
        plain[name]
        for name in ("shared_gate_weight", "shared_up_weight", "shared_down_weight")
        if name in plain
    )
    probabilities = routing_weights.detach().clone().requires_grad_()
    output = expert_computation(
        value,
        expert_ids,
        probabilities,
        *global_weights,
        shared_weights=shared,
        latent_down=plain.get("latent_down_weight"),
        latent_up=plain.get("latent_up_weight"),
    )
    grads = torch.autograd.grad(
        output, (value, probabilities, *plain.values(), *global_weights), dy
    )
    expected = dict(zip(names, grads[2 : 2 + len(names)]))
    weight_grads = grads[2 + len(names) :]
    q = config.local_experts
    for gradient in weight_grads:
        dist.all_reduce(gradient, group=group)
    home = [g[rank * q : (rank + 1) * q] for g in weight_grads]
    values = (
        home
        if config.compute_precision == "bf16"
        else [row for bank in home for row in bank]
    )
    expected.update(zip(expert_names, values))
    return output.detach().cpu(), [
        grads[0].detach().cpu(),
        grads[1].detach().cpu(),
        *(expected[name].detach().cpu() for name in named if name != "router_weight"),
    ]
