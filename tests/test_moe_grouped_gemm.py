"""Grouping for large half-precision expert forward and input-gradient products."""

from types import SimpleNamespace

import pytest
import torch

from mlops.kernels import moe_grouped_gemm as gemm


def test_grouping_respects_shape_dtype_and_shared_memory(monkeypatch):
    pytest.importorskip("triton")
    device = torch.device("cuda:1")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(
            shared_memory_per_block_optin=101376 if d == device else 65536
        ),
    )
    for dtype in (torch.bfloat16, torch.float16):
        assert gemm._mm_config(256, 256, 256, dtype, device) == (
            (128, 128, 32, 4, 4),
            8,
        )
    for args in (
        (255, 512, 2048, torch.bfloat16, device),
        (256, 32, 2048, torch.bfloat16, device),
        (256, 2048, 32, torch.bfloat16, device),
        (256, 512, 2048, torch.float32, device),
        (256, 512, 2048, torch.bfloat16, torch.device("cuda:0")),
    ):
        assert gemm._mm_config(*args) == (gemm._tiles(*args), 1)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "counts,gather",
    [
        ([513], False),  # Fewer than eight row tiles.
        ([1024], False),  # One full group.
        ([0, 129, 384, 1, 766], True),  # Empty expert and a partial second group.
    ],
)
def test_grouped_expert_rows_and_column_tails(counts, gather, dtype):
    pytest.importorskip("triton")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    if gemm._mm_config(256, 513, 545, dtype, torch.device("cuda"))[1] != 8:
        pytest.skip("Insufficient shared memory for grouped traversal")
    g = torch.Generator(device="cuda").manual_seed(42)

    def values(*shape):
        # Integer products sum exactly in FP32, even with a different reduction order.
        return torch.randint(-2, 3, shape, device="cuda", dtype=dtype, generator=g)

    rows = sum(counts)
    k, n = 545, 513
    offsets = torch.tensor([0, *counts], device="cuda").cumsum(0).int()
    weight = values(len(counts), n, k)
    top_k = 2 if gather else 1
    x = values(rows // top_k, k)
    order = None
    if gather:
        permutation = torch.randperm(rows, device="cuda", generator=g)
        order = permutation.repeat_interleave(2)[::2]
    routed = x if order is None else x[order // top_k]
    grad = values(n, rows).T
    y = gemm.grouped_mm_forward(x, weight, offsets, order=order, top_k=top_k)
    dx = gemm.grouped_mm_dgrad(grad, weight, offsets)

    for w, a, dy, out, da in zip(
        weight,
        routed.split(counts),
        grad.split(counts),
        y.split(counts),
        dx.split(counts),
        strict=True,
    ):
        torch.testing.assert_close(
            out, (a.float() @ w.float().T).to(dtype), rtol=0, atol=0
        )
        torch.testing.assert_close(
            da, (dy.float() @ w.float()).to(dtype), rtol=0, atol=0
        )
