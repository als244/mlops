"""Packed dynamic taps, full weight gradients and the transform used in training."""

import math

import pytest
import torch

from mlops.dynamic_residual_conv import DynamicResidualConv, dynamic_residual_conv


def oracle(x, static, coeff, positions):
    # Index each causal tap in FP64, independently of the CUDA gather and its VJP.
    time = torch.arange(x.shape[1], device=x.device)
    total = x.double()
    for lag in range(static.shape[0]):
        rows = x[:, (time - lag).clamp_min(0)].double()
        valid = (time >= lag) & (positions >= lag)
        weights = (
            coeff[..., lag]
            .double()
            .repeat_interleave(x.shape[-1] // coeff.shape[-2], -1)
        )
        total = total + torch.where(
            valid[..., None], rows * (static[lag].double() + weights), 0.0
        )
    return (total / math.sqrt(2 * static.shape[0] + 1)).to(x.dtype)


@pytest.mark.parametrize("device,taps", [("cpu", 3), ("cuda", 4), ("cuda", 5)])
@pytest.mark.parametrize("shared_positions", [True, False])
def test_packed_strides_and_weight_gradients(device, taps, shared_positions):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(53)

    def rand(*shape):
        return torch.randn(shape, device=device)[..., ::2].detach().requires_grad_()

    x, static, coeff = rand(2, 11, 42), rand(taps, 42), rand(2, 11, 3, 2 * taps)
    pos = torch.tensor(
        [[0, 0, 1, 0, 1, 2, 3, 4, 0, -1, -1], [0, 1, 2, 0, 0, 1, 2, 0, 1, 2, 3]],
        device=device,
    )
    if shared_positions:
        pos = pos[:1]
    grad = rand(2, 11, 42)
    args = (x, static, coeff)
    actual, expected = dynamic_residual_conv(*args, pos), oracle(*args, pos)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    for a, b in zip(
        torch.autograd.grad(actual, args, grad),
        torch.autograd.grad(expected, args, grad),
        strict=True,
    ):
        torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-6)

    def fn(a, s, c):
        return DynamicResidualConv.apply(a, s, c, pos)

    _, backward = torch.func.vjp(fn, *args)
    expected_grads = torch.autograd.grad(oracle(*args, pos), args, grad)
    for a, b in zip(backward(grad), expected_grads, strict=True):
        torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-6)

    transformed = torch.func.grad(lambda a: (fn(a, static, coeff) * grad).sum())(x)
    torch.testing.assert_close(transformed, expected_grads[0], atol=3e-6, rtol=3e-6)


@pytest.mark.parametrize("length", [0, 1, 3])
def test_short_sequences(length):
    x = torch.zeros(2, length, 8, requires_grad=True)
    coeff = torch.zeros(2, length, 2, 4, requires_grad=True)
    static = torch.zeros(4, 8, requires_grad=True)
    pos = torch.zeros(1, length, dtype=torch.long)
    y = dynamic_residual_conv(x, static, coeff, pos)
    assert y.shape == x.shape
    for g, source in zip(
        torch.autograd.grad(y.sum(), (x, static, coeff)),
        (x, static, coeff),
        strict=True,
    ):
        assert g.shape == source.shape
