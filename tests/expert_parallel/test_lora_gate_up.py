"""Check rounding inside the Hopper expert projection without transport."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F


@pytest.mark.gpu
def test_shared_outer_adds_before_bf16_rounding_and_swiglu():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires the SM90 Quack expert kernel")
    pytest.importorskip("quack")
    from mlops.expert_parallel import LoRAConfig, QuackMoEConfig
    from mlops.expert_parallel.quack.lora.shared_outer import SharedOuterExperts

    cfg = QuackMoEConfig(
        ep_size=2, num_experts=4, top_k=2, model_dim=128, expert_hidden_dim=128
    )
    lora = LoRAConfig(rank=32, alpha=16, routed_experts="shared_outer")
    # Two live slots, one empty slot between them and an unused buffer tail.
    cu = torch.tensor([0, 128, 128, 256, 256], device="cuda", dtype=torch.int32)
    x = torch.ones(384, 128, device="cuda", dtype=torch.bfloat16)
    weight = x.new_zeros((4, 256, 128))
    weight[:, :, 0] = 1
    weight[:, ::2, 1] = 2 / 1024
    a = x.new_zeros((1, 64, 128))
    b = x.new_zeros((4, 256, 32))
    a[0, 0, 0] = 1
    a[0, 32, 0] = 0.5
    b[0, ::2, 0] = 6 / 1024
    b[2, 1::2, 0] = 1
    bank = SimpleNamespace(factors=SimpleNamespace(compute_weights=(a, b)))
    experts = SharedOuterExperts(cfg, lora, [bank])
    h, active = experts.up(x, weight, cu)

    # Slot zero has base 1 + 2/1024 and delta 3/1024. Rounding first
    # loses both increments. Using the rounded sum in SwiGLU also changes
    # the activation by one BF16 ulp. Slot two exercises the separate up A.
    gate = torch.zeros(384, 1, device="cuda")
    gate[:128] = 1 + 5 / 1024
    gate[128:256] = 1 + 2 / 1024
    up = torch.zeros_like(gate)
    up[:128] = 1
    up[128:256] = 1.25
    for actual, expected in (
        (h[:, ::2], gate),
        (h[:, 1::2], up),
        (active, F.silu(gate) * up),
    ):
        torch.testing.assert_close(
            actual, expected.bfloat16().expand_as(actual), rtol=0, atol=0
        )
