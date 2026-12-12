"""Prepare ordinary tensors for the independent PyTorch reference."""

import torch
import torch.distributed as dist

from mlops.expert_parallel.reference import expert_computation


def torch_reference(layer, x, dy, group, expert_ids, routing_weights):
    config = layer.config
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    named = dict(layer.named_parameters())
    local = [weight.detach().dequantize() for weight in layer.expert_parameters()]
    expert_names = ["gate_up_weight", "down_weight"]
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
        global_weights[0][:, 0::2],
        global_weights[0][:, 1::2],
        global_weights[1],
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
    expected.update(
        {
            name: g[rank * q : (rank + 1) * q]
            for name, g in zip(expert_names, weight_grads)
        }
    )
    return output.detach().cpu(), [
        grads[0].detach().cpu(),
        grads[1].detach().cpu(),
        *(expected[name].detach().cpu() for name in named if name != "router_weight"),
    ]
