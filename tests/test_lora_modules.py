"""Independent dense/grouped math, trainability, aliasing and gradient demand."""

import importlib
from itertools import product

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from mlops import head_loss
from mlops.lora import LoRAConfig, apply_lora, parameter_report
from mlops.lora.grouped import grouped_linear
from mlops.providers.routed_rows import combine_rows, sum_rows


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("top_k", [1, 3, 8])
def test_unweighted_expert_sum_and_gradient(device, top_k):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(173)
    tokens, width = 13, 37
    assignments = tokens * top_k
    order = torch.randperm(assignments, device=device, dtype=torch.int32)
    slots = torch.argsort(order).to(torch.int32).reshape(tokens, top_k)
    y = torch.randn(width, assignments, dtype=torch.bfloat16, device=device).T
    y.requires_grad_()
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: saved.append(t) or t, lambda t: t
    ):
        actual = sum_rows(y, order, slots)
    expected = y[slots.long()].float().sum(1).to(y.dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(saved) == 2 and all(t.dtype == torch.int32 for t in saved)
    grad = torch.randn(width, tokens, dtype=y.dtype, device=device).T
    (dy,) = torch.autograd.grad(actual, y, grad)
    torch.testing.assert_close(dy, grad[order.long() // top_k], rtol=0, atol=0)


@pytest.mark.parametrize("width,top_k", [(37, 1), (259, 3), (2048, 8)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_weighted_combine_backward_uses_the_expert_permutation(width, top_k, dtype):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(121)
    tokens = 17
    order = torch.randperm(tokens * top_k, device="cuda", dtype=torch.int32)
    slots = order.argsort().int().view(tokens, top_k)
    y = torch.randn(
        order.numel(), width, device="cuda", dtype=dtype, requires_grad=True
    )
    weights = torch.randn(tokens, top_k, device="cuda", requires_grad=True)
    residual = y.new_zeros(tokens, width, requires_grad=True)
    dy = torch.randn(width, tokens, device="cuda", dtype=dtype).T
    combined = combine_rows(y, order, slots, weights, residual)
    actual = torch.autograd.grad(combined, (y, weights, residual), dy)
    expected = (
        (dy[order.long() // top_k].float() * weights.flatten()[order.long(), None]).to(
            dtype
        ),
        (y[slots.long()].float() * dy[:, None, :].float()).sum(-1),
        dy,
    )
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, atol=1e-4, rtol=2e-5)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("alpha", [5, 7])
def test_dense_matches_merged_weight_gradients(compiled, alpha):
    torch.manual_seed(603)
    layer = apply_lora(nn.Linear(19, 13), LoRAConfig(5, alpha), targets=[""])
    with torch.no_grad():
        layer.lora_b.normal_(std=0.07)
    x = torch.randn(11, 19, requires_grad=True)
    call = (
        torch.compile(layer, fullgraph=True, backend="aot_eager") if compiled else layer
    )
    y = call(x)
    oracle = F.linear(
        x, layer.weight + (alpha / 5) * layer.lora_b @ layer.lora_a, layer.bias
    )
    seed = torch.randn_like(y)
    actual = torch.autograd.grad(
        y, (x, layer.lora_a, layer.lora_b), seed, retain_graph=True
    )
    expected = torch.autograd.grad(oracle, (x, layer.lora_a, layer.lora_b), seed)
    torch.testing.assert_close(y, oracle)
    torch.testing.assert_close(actual, expected)
    assert not layer.weight.requires_grad and not layer.bias.requires_grad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rank,alpha", [(5, 7), (16, 16), (32, 16)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_dense_projection_add_matches_separate_adapter(rank, alpha, dtype):
    torch.manual_seed(833)
    base = nn.Linear(41, 153, dtype=dtype, device="cuda")
    layer = apply_lora(
        base, LoRAConfig(rank, alpha), targets=[""], trainable_base=["weight", "bias"]
    )
    with torch.no_grad():
        layer.lora_b.normal_(std=0.08)
    x = torch.randn(3, 17, 41, device="cuda", dtype=dtype, requires_grad=True)
    out = layer(x)
    inner = F.linear(x, layer.lora_a.to(dtype))
    delta = F.linear(inner, layer.lora_b.to(dtype))
    expected = F.linear(x, layer.weight, layer.bias) + delta * (alpha / rank)
    seed = torch.randn_like(out)
    params = (x, layer.weight, layer.bias, layer.lora_a, layer.lora_b)
    actual_grad = torch.autograd.grad(out, params, seed)
    expected_grad = torch.autograd.grad(expected, params, seed)
    tol = 0.016 if dtype == torch.bfloat16 else 0.002
    torch.testing.assert_close(out, expected, rtol=tol, atol=tol)
    for a, b in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows,width", [(7, 0), (0, 19)])
def test_empty_low_rank_projection_gradients(rows, width):
    from mlops.lora.linear import _projection_add

    kwargs = {"dtype": torch.bfloat16, "device": "cuda", "requires_grad": True}
    base = torch.empty(rows, width, **kwargs)
    inner = torch.empty(rows, 16, **kwargs)
    weight = torch.empty(width, 16, **kwargs)
    result = _projection_add(base, inner, weight, 1.0)
    expected = base + F.linear(inner, weight)
    params = (base, inner, weight)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(
        torch.autograd.grad(result.sum(), params),
        torch.autograd.grad(expected.sum(), params),
    )


def test_aliases_original_parameters_and_selection_errors():
    model = nn.Module()
    model.first = nn.Linear(9, 7)
    model.alias = model.first
    original = model.first.weight
    apply_lora(
        model, LoRAConfig(3, 3), targets=["first"], trainable_base=["alias.bias"]
    )
    assert model.first is model.alias and model.first.weight is original
    assert model.first.bias.requires_grad and not original.requires_grad
    assert parameter_report(model)["trainable_parameters"] == 3 * 9 + 7 * 3 + 7
    with pytest.raises(ValueError, match="already"):
        apply_lora(model, LoRAConfig(), targets=["first"])
    fresh = nn.Sequential(nn.Linear(3, 4), nn.ReLU())
    with pytest.raises(TypeError, match="no LoRA conversion"):
        apply_lora(fresh, LoRAConfig(), targets=["0", "1"])
    assert isinstance(fresh[0], nn.Linear) and fresh[0].weight.requires_grad
    with pytest.raises(ValueError, match="matched no"):
        apply_lora(fresh, LoRAConfig(), targets=["missing"])


@pytest.mark.parametrize("need_x,need_weight", list(product([False, True], repeat=2)))
def test_grouped_projection_skips_frozen_weight_work(need_x, need_weight, monkeypatch):
    module = importlib.import_module("mlops.lora.grouped")
    torch.manual_seed(735)
    x = torch.randn(13, 9, requires_grad=need_x)
    w = torch.randn(4, 7, 9, requires_grad=need_weight)
    offsets = torch.tensor(
        [0, 3, 3, 11, 13], dtype=torch.int32
    )  # includes empty expert
    calls = []
    real = module.grouped_mm_wgrad

    def wgrad(*args, **kwargs):
        calls.append(args[3])
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "grouped_mm_wgrad", wgrad)
    y = grouped_linear(x, w, offsets)
    expected = torch.cat(
        [x[int(offsets[i]) : int(offsets[i + 1])] @ w[i].T for i in range(4)]
    )
    torch.testing.assert_close(y, expected)
    if need_x or need_weight:
        selected = [t for t in (x, w) if t.requires_grad]
        seed = torch.randn_like(y)
        actual = torch.autograd.grad(y, selected, seed)
        target = torch.autograd.grad(expected, selected, seed)
        torch.testing.assert_close(actual, target)
    assert len(calls) == int(need_weight)


@pytest.mark.parametrize(
    "need_hidden,need_head", list(product([False, True], repeat=2))
)
def test_frozen_head_saves_only_requested_vjp_seeds(need_hidden, need_head):
    torch.manual_seed(173)
    x = torch.randn(7, 11, requires_grad=need_hidden)
    weight = torch.randn(29, 11, requires_grad=need_head)
    targets = torch.randint(29, (7,))
    saved = []

    def pack(t):
        saved.append(tuple(t.shape))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        actual = head_loss(x, weight, targets, chunk_size=3)
    expected = F.cross_entropy(x @ weight.T, targets)
    torch.testing.assert_close(actual, expected)
    assert ((29, 11) in saved) == need_head
    assert ((7, 11) in saved) == need_hidden
    if need_hidden or need_head:
        selected = [t for t in (x, weight) if t.requires_grad]
        torch.testing.assert_close(
            torch.autograd.grad(actual, selected),
            torch.autograd.grad(expected, selected),
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(17, 9), (768, 32), (32, 1024), (768, 1024)])
def test_grouped_cuda_projections_and_gradients(dtype, shape):
    torch.manual_seed(186)
    d, h = shape
    x = (torch.randn(173, d, device="cuda", dtype=dtype) * 0.1).requires_grad_()
    w = (torch.randn(4, h, d, device="cuda", dtype=dtype) * 0.1).requires_grad_()
    offsets = torch.tensor([0, 57, 57, 129, 173], device="cuda", dtype=torch.int32)
    y = grouped_linear(x, w, offsets)
    seed = torch.randn_like(y) * 0.1
    grads = torch.autograd.grad(y, (x, w), seed)
    # A BF16 cuBLAS reference may truncate partial reductions. Use independent
    # FP64 products so its rounding cannot reject the more accurate grouped VJP.
    ref_x = x.detach().cpu().double().requires_grad_()
    ref_w = w.detach().cpu().double().requires_grad_()
    ref = torch.cat(
        [
            ref_x[a:b] @ ref_w[i].T
            for i, (a, b) in enumerate([(0, 57), (57, 57), (57, 129), (129, 173)])
        ]
    )
    expected = torch.autograd.grad(ref, (ref_x, ref_w), seed.cpu().double())
    tolerance = (
        {"atol": 2e-3, "rtol": 2e-2}
        if dtype == torch.bfloat16
        else {"atol": 2e-4, "rtol": 2e-3}
    )
    torch.testing.assert_close(y.cpu(), ref.to(dtype), **tolerance)
    torch.testing.assert_close(
        tuple(grad.cpu() for grad in grads),
        tuple(grad.to(dtype) for grad in expected),
        **tolerance,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("indexed", [False, True])
def test_accumulating_grouped_wgrad_preserves_each_rounding_and_live_dx(
    device, dtype, indexed
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from torch.utils.flop_counter import FlopCounterMode

    from mlops.lora.grouped import _accumulate, _backward

    torch.manual_seed(862)
    experts, out_width, in_width, rows = 4, 19, 13, 34
    top_k = 2 if indexed else 1
    x = torch.randn(in_width, rows // top_k, device=device, dtype=torch.bfloat16).T
    w = torch.randn(experts, out_width, in_width, device=device, dtype=x.dtype)
    offsets = torch.tensor([0, 1, 1, 26, rows], device=device, dtype=torch.int32)
    order = torch.randperm(rows, dtype=torch.int32, device=device) if indexed else None
    running = torch.randn(
        experts, in_width, out_width, dtype=dtype, device=device
    ).transpose(1, 2)
    expected = running.clone()
    original_empty_expert = running[1].clone()
    for step in range(4):
        grad = torch.randn(out_width, rows, dtype=x.dtype, device=device).T
        args = (
            grad,
            x,
            w if step % 2 else None,
            offsets,
            list(w.shape),
            dtype,
            order,
            top_k,
        )
        dx, dw = _backward(*args)
        expected.add_(dw)
        with FlopCounterMode(display=False) as counter:
            actual_dx, consumed = _accumulate(*args, [running], [1], 1)
        assert consumed.numel() == 0
        assert actual_dx.numel() == 0 if dx is None else torch.equal(actual_dx, dx)
        assert torch.equal(running, expected)
        assert (
            counter.get_total_flops()
            == 2 * rows * in_width * out_width * (1 + (dx is not None))
            + running.numel()
        )
    assert torch.equal(running[1], original_empty_expert)


def test_grouped_wgrad_rejects_read_write_aliases_and_overlapping_destinations():
    from mlops.lora.grouped import _accumulate

    x = torch.ones(3, 8)
    w = torch.full((2, 4, 8), 7.0)
    args = (
        torch.ones(3, 4),
        x,
        w,
        torch.tensor([0, 2, 3]),
        list(w.shape),
        w.dtype,
        None,
        1,
    )
    for dest, reason in [
        (w, "aliases"),
        (w[:, :1].expand_as(w), "geometry"),
        (w.double(), "geometry"),
    ]:
        with pytest.raises(ValueError, match=reason):
            _accumulate(*args, [dest], [1], 1)
    with pytest.raises(ValueError, match="index 1"):
        _accumulate(*args, [w.clone()], [0], 1)
    assert torch.equal(w, torch.full_like(w, 7.0))
