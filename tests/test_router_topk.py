"""Local and expert-parallel softmax routing preserve full FP32 selection."""

import pytest
import torch

from mlops.expert_parallel.quack.router import route_op
from mlops.kernels import moe_router
from mlops.providers.routed_rows import routing


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize(
    "rows,experts,k", [(0, 8, 1), (7, 13, 5), (11, 37, 17), (515, 256, 8)]
)
def test_router_matches_reference_and_layouts(rows, experts, k, normalize):
    mode = "topk_then_softmax" if normalize else "softmax_then_topk"
    rng = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(rows, experts, device="cuda", generator=rng)
    if rows:
        x[0].zero_()
        x[0, 1::2] = -0.0
        x[1].fill_(-float("inf"))
        x[1, :k] = torch.arange(k, device=x.device)
    if experts == 256 and normalize:
        # The eighth and ninth experts differ by one FP32 ULP. The previous
        # index-in-mantissa router selected expert 8 instead of expert 224.
        x[2].fill_(-1)
        x[2, 1:8] = 2
        x[2, 8] = 1
        x[2, 224] = torch.nextafter(x[2, 8], x.new_tensor(2))
    x.requires_grad_()
    p, ids, counts = route_op(x, k, normalize)
    lp, li = routing(x, k, mode)
    torch.testing.assert_close(ids, li, rtol=0, atol=0)
    torch.testing.assert_close(p, lp, rtol=0, atol=0)
    reference_logits = x.detach().double().requires_grad_()
    scores = reference_logits if normalize else reference_logits.softmax(-1)
    expected_ids = scores.argsort(dim=-1, descending=True, stable=True)[:, :k]
    expected = scores.gather(1, expected_ids)
    if normalize:
        expected = expected.softmax(-1)
    torch.testing.assert_close(ids.long(), expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(p.double(), expected, rtol=5e-7, atol=1e-7)
    expected_counts = torch.bincount(ids.long().flatten(), minlength=experts).int()
    torch.testing.assert_close(counts, expected_counts, atol=0, rtol=0)
    dy = torch.randn(p.shape, generator=rng, device=p.device)
    (ep_grad,) = torch.autograd.grad(p, x, dy)
    (local_grad,) = torch.autograd.grad(lp, x, dy)
    (ref_grad,) = torch.autograd.grad(expected, reference_logits, dy.double())
    torch.testing.assert_close(ep_grad, local_grad, rtol=0, atol=0)
    torch.testing.assert_close(ep_grad.double(), ref_grad, rtol=2e-5, atol=2e-7)


def test_frequency_counts_non_power_of_two_experts_on_cpu():
    ids = torch.tensor([[1, 5, 3], [3, 0, 1]], dtype=torch.int32)
    assert moe_router.expert_frequency(ids, 7).tolist() == [1, 2, 0, 2, 0, 1, 0]


def test_adapter_imports_reuse_the_shared_routing_operators():
    from mlops.lora import routing as original
    from mlops.providers import routed_rows

    for name in original.__all__:
        assert getattr(original, name) is getattr(routed_rows, name)
