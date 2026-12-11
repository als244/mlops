"""Shared-outer expert LoRA against independently merged expert weights."""

import pytest
import torch
from torch.nn import functional as F

from mlops.lora.experts import expert_lora, factor_shapes


def _reference(x, residual, router, gate_up, down, a13, b13, a2, b2, k, scale):
    logits = x.float() @ router.float().T
    values, ids = logits.topk(k, dim=-1)
    scores = values.softmax(-1)
    y = residual.float()
    for e in range(len(down)):
        delta = torch.cat(
            [
                b.float() @ a.float()
                for a, b in zip(a13[0].chunk(2), b13[e].chunk(2), strict=True)
            ]
        )
        g, u = F.linear(x.float(), gate_up[e].float() + scale * delta).chunk(2, -1)
        v = F.linear(
            F.silu(g) * u, down[e].float() + scale * (b2[0].float() @ a2[e].float())
        )
        y = y + (scores * (ids == e)).sum(-1, keepdim=True) * v
    return y


def _values(device, dtype, width, inner, rank):
    torch.manual_seed(117)
    e = 8

    def create(*shape):
        return torch.randn(*shape, device=device, dtype=dtype) * shape[-1] ** -0.5

    x = create(37, width).requires_grad_()
    residual = create(*x.shape).requires_grad_()
    router = create(e, width).float().requires_grad_()
    gate_up, down = create(e, 2 * inner, width), create(e, width, inner)
    factors = [
        create(*s).requires_grad_()
        for s in factor_shapes(gate_up.shape, down.shape, rank, "shared_outer")
    ]
    return (x, residual, router, gate_up, down, *factors)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("k,rank,scale", [(1, 5, 1.0), (3, 16, 1.5), (8, 32, 0.75)])
def test_shared_outer_gradients_and_update(device, k, rank, scale):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA")
    args = _values(device, torch.float32, 64, 48, rank)
    ref = [a.detach().clone().requires_grad_(a.requires_grad) for a in args]
    opt = [torch.optim.AdamW(group[5:], lr=1e-3, eps=1e-5) for group in (args, ref)]
    dy = torch.randn_like(args[0])
    for _ in range(2):
        out = expert_lora(
            *args,
            top_k=k,
            routing_mode="topk_then_softmax",
            scale=scale,
            implementation="builtin",
        )[0]
        expected = _reference(*ref, k, scale)
        torch.testing.assert_close(out, expected, atol=3e-6, rtol=2e-5)
        for value in (*args, *ref):
            value.grad = None
        out.backward(dy)
        expected.backward(dy)
        for actual, reference in zip(args, ref, strict=True):
            torch.testing.assert_close(
                actual.grad, reference.grad, atol=8e-6, rtol=1e-4
            )
        for optimizer in opt:
            optimizer.step()
        for actual, reference in zip(args[5:], ref[5:], strict=True):
            torch.testing.assert_close(actual, reference, atol=6e-6, rtol=1e-4)


@pytest.mark.parametrize("parts", [(128, 128, 256, 256), (40, 40)])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_split_projections_match_independent_adapters(parts, device):
    from mlops.lora.config import LoRAConfig
    from mlops.lora.linear import LoRALinear

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA")
    torch.manual_seed(34)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    base = torch.nn.Linear(64, sum(parts), device=device, dtype=dtype, bias=False)
    base.lora_splits = parts
    layer = LoRALinear(base, LoRAConfig(rank=4, alpha=8, split_projections=True))
    with torch.no_grad():
        layer.lora_b.normal_()
    x = torch.randn(3, 37, 64, device=device, dtype=dtype, requires_grad=True)
    y = layer(x)
    a, b = layer.lora_a.to(dtype), layer.lora_b.to(dtype)
    delta = torch.cat(
        [
            F.linear(z, bb)
            for z, bb in zip(F.linear(x, a).split(4, -1), b.split(parts), strict=True)
        ],
        -1,
    )
    ref = F.linear(x, base.weight) + 2 * delta
    grad = torch.randn_like(ref)
    actual = torch.autograd.grad(y, (x, layer.lora_a, layer.lora_b), grad)
    expected = torch.autograd.grad(ref, (x, layer.lora_a, layer.lora_b), grad)
    torch.testing.assert_close(y, ref)
    for g, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(g, e, atol=1e-5, rtol=1e-4)


def test_incompatible_factor_layout_rejected_before_dispatch():
    args = _values("cpu", torch.float32, 64, 48, 4)
    with pytest.raises(ValueError, match="invalid shared_outer"):
        expert_lora(
            *args[:-1],
            args[-1].expand(8, -1, -1),
            top_k=2,
            routing_mode="topk_then_softmax",
            scale=1.0,
        )
    with pytest.raises(ValueError, match="expert weights"):
        factor_shapes((8, 96, 64), (4, 64, 48), 4, "shared_outer")
