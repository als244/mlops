"""Exercise fixed and tuned expert launches without requiring a GPU."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("precision", ["bf16", "fp8_current"])
def test_fixed_expert_tiles_request_dynamic_persistence(precision):
    pytest.importorskip("quack")
    from mlops.expert_parallel.quack.lora.math import LORA_GEMM
    from mlops.kernels.quack_moe.policy import select_policy

    assert LORA_GEMM.is_dynamic_persistent
    config = SimpleNamespace(
        feature_dim=7168,
        expert_hidden_dim=2048,
        num_experts=64,
        top_k=8,
        local_experts=32,
        ep_size=2,
        token_padding=128,
    )
    for tokens in (None, 2048, 4096, 8192, 16384, 32768, 65536):
        config.tokens_per_rank = tokens
        policy = select_policy(config, precision=precision)
        tiles = [tile for tile in policy.as_dict().values() if isinstance(tile, dict)]
        assert len(tiles) == 6
        assert all(tile["is_dynamic_persistent"] for tile in tiles)


@pytest.mark.parametrize("tuned", [True, False])
def test_expert_forward_and_backward_always_request_dynamic_scheduling(
    monkeypatch, tuned
):
    pytest.importorskip("quack")
    from mlops.kernels.quack_moe import bf16

    calls = []

    def record(*args, **kwargs):
        assert kwargs["dynamic_scheduler"] is True
        assert (kwargs.get("config") is None) == tuned
        calls.append(kwargs.get("cu_seqlens_k") is not None)

    for name in ("gemm", "gemm_act", "gemm_dact", "weighted_output"):
        monkeypatch.setattr(bf16, name, record)
    monkeypatch.setattr(bf16, "gemm_tuned", SimpleNamespace(fn=record))
    op = bf16.QuackExperts(tuned=tuned)
    x = torch.empty(16, 32)
    w = torch.empty(8, 32, 32)
    cu = torch.arange(0, 17, 2, dtype=torch.int32)
    p = torch.empty(16)
    bank = SimpleNamespace(
        cfg=SimpleNamespace(local_experts=4),
        out_features=32,
        local_home_grad=w[:4],
        local_replica_grad=w[4:],
    )
    op.up(x, w, cu)
    op.down(x, w, p, cu, x)
    op.down_backward(x, w, x, p, cu)
    op.input_gradient(x, w, cu, x)
    op.weight_gradient(x, x, cu, bank)
    assert calls == [False] * 4 + [True] * 2
