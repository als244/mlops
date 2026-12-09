"""Independent tensor expressions for Qwen4 gates, packed hashes and lexical convolution."""

import pytest
import torch
from torch.nn import functional as F

from mlops import grouped_rms_norm, qwen4

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


def compare_vjp(actual, expected, inputs, dtype):
    dy = torch.randn_like(expected)
    got = torch.autograd.grad(actual, inputs, dy)
    reference = torch.autograd.grad(expected, inputs, dy)
    tol = {torch.bfloat16: 0.032, torch.float16: 0.003, torch.float32: 4e-5}[dtype]
    for a, b in zip((actual, *got), (expected, *reference), strict=True):
        torch.testing.assert_close(a, b, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
@pytest.mark.parametrize("train_gain", (True, False))
def test_grouped_zero_centered_norm(dtype, train_gain):
    torch.manual_seed(271)
    x = (
        torch.randn(2, 9, 63, 3, device="cuda", dtype=dtype)
        .transpose(-1, -2)
        .requires_grad_()
    )
    w = torch.randn(3, 63, device="cuda", dtype=dtype, requires_grad=train_gain)
    y = grouped_rms_norm(x, w, eps=1e-6, zero_centered=True)
    normed = x.float() * (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    compare_vjp(
        y, (normed * (1 + w.float())).to(dtype), (x, w) if train_gain else (x,), dtype
    )


@pytest.mark.parametrize("train_gain", (False, True))
def test_compiled_grouped_norm_with_branch_and_skip_gradients(train_gain):
    torch.manual_seed(337)
    dtype = torch.bfloat16
    x = torch.randn(19, 4, 192, dtype=dtype, device="cuda", requires_grad=True)
    gain = torch.randn(4, 192, dtype=dtype, device="cuda", requires_grad=train_gain)

    # Exact BF16 integer products and sums isolate the norm derivative from
    # compiler reassociation of the three incoming branch gradients.
    def cotangent():
        return torch.randint(-3, 4, x.shape, device=x.device).to(dtype)

    a, b, c = (cotangent() for _ in range(3))

    def block(x, w, a, b, c):
        y = grouped_rms_norm(x, w, eps=1e-6, zero_centered=True)
        return x, y * a, y * b, y * c

    outputs = torch.compile(block, fullgraph=True)(x, gain, a, b, c)
    normalized = x.float() * (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    y = (normalized * (1.0 + gain.float())).to(dtype)
    reference = (x, y * a, y * b, y * c)
    seeds = tuple(cotangent() for _ in outputs)
    params = (x, gain) if train_gain else (x,)
    actual = torch.autograd.grad(outputs, params, seeds)
    expected = torch.autograd.grad(reference, params, seeds)
    for got, target in zip((*outputs, *actual), (*reference, *expected), strict=True):
        torch.testing.assert_close(got, target, rtol=0.032, atol=0.065)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_stream_gates(dtype):
    torch.manual_seed(33)

    def rows(*size):
        return torch.randn(*size, device="cuda", dtype=dtype, requires_grad=True)

    residual, logits = rows(2, 7, 63, 3).transpose(-1, -2), rows(2, 7, 3, 63)
    branch, gate = rows(2, 7, 63), rows(2, 7, 3)
    compare_vjp(
        qwen4.stream_mix(residual, logits),
        (residual * logits.sigmoid()).mean(-2),
        (residual, logits),
        dtype,
    )
    compare_vjp(
        qwen4.stream_inject(residual, branch, gate),
        residual + branch.unsqueeze(-2) * gate.unsqueeze(-1),
        (residual, branch, gate),
        dtype,
    )


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
@pytest.mark.parametrize("train_weight", (True, False))
def test_packed_lexical_convolution(dtype, train_weight):
    torch.manual_seed(78)
    pos = torch.tensor(
        [[0, 1, 2, 0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5, 6, 7, 8]], device="cuda"
    )
    x, res = (
        torch.randn(2, 9, 41, device="cuda", dtype=dtype, requires_grad=True)
        for _ in range(2)
    )
    weight = torch.randn(41, 4, device="cuda", dtype=dtype, requires_grad=train_weight)
    taps = x.float() * weight[:, -1].float()
    for lag in range(1, 4):
        prior = F.pad(x, (0, 0, lag * 2, 0))[:, :9]
        taps = (
            taps
            + prior.float()
            * (pos >= lag * 2).unsqueeze(-1)
            * weight[:, -lag - 1].float()
        )
    inputs = (x, res, weight) if train_weight else (x, res)
    compare_vjp(
        qwen4.ple_conv(x, weight, pos, res, 2),
        res + F.silu(taps.to(dtype)),
        inputs,
        dtype,
    )


def test_hash_wraps_int64_and_respects_eos_and_packing():
    ids = torch.tensor([[12, 8, 2, 4, 6, 999999, 3], [5, 4, 3, 2, 1, 0, 4]])
    pos = torch.tensor([[0, 1, 2, 3, 0, 1, 2], [0, 1, 0, 1, 2, 3, 4]])
    mult = torch.tensor([2**61 + 211, 2**55 + 53, -(2**54) + 1, 43])
    sizes = torch.tensor([31, 13, 0, 17, 1, 5], dtype=torch.int32)
    offsets = torch.tensor([0, 31, 44, 45, 62, 63], dtype=torch.int32)
    args = (ids, pos, mult, sizes, offsets)
    reference = qwen4.ngram_indices(*args, 2)
    got = qwen4.ngram_indices(*(x.cuda() for x in args), 2)
    torch.testing.assert_close(got.cpu(), reference, atol=0, rtol=0)


@pytest.mark.parametrize("ratio", (1, 3, 4, 16))
def test_packed_index_compression_on_strided_keys(ratio):
    torch.manual_seed(9)
    keys = torch.randn(2, 13, 3, 29, dtype=torch.bfloat16)[:, :, 1]
    pos = torch.tensor(
        [[*range(5), *range(8)], [*range(2), *range(3), *range(8)]], dtype=torch.int32
    )
    got = qwen4.compress_keys(keys.cuda(), pos.cuda(), ratio)
    expected = qwen4.compress_keys(keys, pos, ratio)
    for a, b in zip(got, expected, strict=True):
        torch.testing.assert_close(a.cpu(), b, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16, torch.float32))
@pytest.mark.parametrize("train_gains", ((True, True), (False, True), (False, False)))
def test_engram_normalized_dot_and_vjp(dtype, train_gains):
    from mlops.providers.builtin.qwen4_normalized_dot import normalized_dot

    torch.manual_seed(782)
    k, q = (
        torch.randn(2, 9, 63, 3, device="cuda", dtype=dtype)
        .transpose(-1, -2)
        .requires_grad_()
        for _ in range(2)
    )
    wk, wq = [
        torch.randn(3, 63, device="cuda", dtype=dtype, requires_grad=need)
        for need in train_gains
    ]

    def norm(x, w):
        return (
            x.float()
            * (x.float().square().mean(-1, keepdim=True) + 1.0e-6).rsqrt()
            * (1.0 + w.float())
        ).to(dtype)

    ref = (norm(k, wk) * norm(q, wq)).sum(-1)
    compare_vjp(
        normalized_dot(k, q, wk, wq, 1.0e-6),
        ref,
        tuple(x for x in (k, q, wk, wq) if x.requires_grad),
        dtype,
    )
