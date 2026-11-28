import math

import pytest
import torch

from mlops.inkling_activation import (
    packed_residual_conv,
    residual_tap_mix,
    routed_softcapped_swiglu,
    sigmoid_gated_value,
)
from mlops.l2_norm import clip_vector_norm, l2_clip_scale
from mlops.rms_norm import rms_concat, rms_normalize_fp32


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="qualified SM120 FP32 row reduction",
)
@pytest.mark.parametrize("streams,offset", [(1, 0), (3, 0), (1, 1)])
@pytest.mark.parametrize("storage_dtype", [torch.float32, torch.bfloat16])
def test_fused_rms_preserves_checkpoint_rounding_and_weight_gradient(
    streams, offset, storage_dtype
):
    from mlops.rms_norm import rms_gain_cast, rms_normalize_fp32

    torch.manual_seed(37)
    h = 2304
    bank = torch.randn(4099, streams * h + offset, device="cuda").to(storage_dtype)
    x = bank[:, -h:].detach().requires_grad_()
    x.detach()[0].zero_()
    gain = torch.randn(h, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    raw = x.detach().float().requires_grad_()
    ref = raw * raw.square().mean(-1, keepdim=True).add(1.0e-6).rsqrt()
    assert torch.equal(rms_normalize_fp32(x), ref)
    for dtype in (torch.bfloat16, torch.float32):
        expected = (ref * gain.float()).to(dtype)
        actual = rms_gain_cast(x, gain, 1.0e-6, dtype)
        assert torch.equal(actual, expected)
        grad = torch.randn_like(actual)
        dx, dw = torch.autograd.grad(actual, (x, gain), grad, retain_graph=True)
        ref_dx, ref_dw = torch.autograd.grad(
            expected, (raw, gain), grad, retain_graph=True
        )
        assert dx.dtype == storage_dtype
        torch.testing.assert_close(
            dx.float(),
            ref_dx,
            atol=2e-5,
            rtol=2e-6 + (2**-8 if storage_dtype == torch.bfloat16 else 0),
        )
        assert torch.equal(dw, ref_dw)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 message-gate rows",
)
def test_rms_concat_reads_strided_messages_and_preserves_both_gradients():
    torch.manual_seed(41)
    width = 2304
    x = torch.randn(
        1, 4099, width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    bank = torch.randn(1, 4099, 4, width, device="cuda", dtype=x.dtype)
    msg = bank[:, :, 2].detach().requires_grad_()
    observed = rms_concat(x, msg, 1e-6, x.dtype)
    expected = torch.cat((rms_normalize_fp32(x), rms_normalize_fp32(msg)), -1).to(
        x.dtype
    )
    assert torch.equal(observed, expected)
    grad = torch.randn_like(observed)
    for dx, ref in zip(
        torch.autograd.grad(observed, (x, msg), grad),
        torch.autograd.grad(expected, (x, msg), grad),
        strict=True,
    ):
        assert torch.equal(dx, ref)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 head clipping",
)
@pytest.mark.parametrize("has_gain", [False, True])
def test_clip_vector_norm_preserves_head_rounding_and_full_parameter_gradients(
    has_gain,
):
    torch.manual_seed(37)
    x = torch.randn(2, 513, 8, 128, device="cuda", dtype=torch.bfloat16)
    x[:, ::2] *= 3
    x[:, 0] = 0
    x.requires_grad_()
    gain = torch.randn(8, 128, device="cuda", requires_grad=True) if has_gain else None
    limit = 22.627416997969522
    raw = x.float() if gain is None else x.float() * gain
    expected = (raw * l2_clip_scale(raw, limit)).to(x.dtype)
    observed = clip_vector_norm(x, limit, gain)
    assert torch.equal(observed, expected)
    # Attention supplies head-major gradients to the token-major projection.
    grad = torch.randn(2, 8, 513, 128, device="cuda", dtype=x.dtype).transpose(1, 2)
    inputs = (x,) if gain is None else (x, gain)
    for dx, ref in zip(
        torch.autograd.grad(observed, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
        strict=True,
    ):
        torch.testing.assert_close(dx, ref, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA packed residual kernels"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_residual_conv_cuda(dtype):
    torch.manual_seed(19)

    # Exercise odd strides, broadcasting positions, short documents and a partial tile.
    def tensor(*shape):
        return torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)

    x = tensor(2, 41, 42)[..., ::2]
    w = tensor(21, 1, 4)
    positions = (torch.arange(41, device="cuda") % 3)[None]
    grad = tensor(2, 41, 42)[..., ::2]
    observed = packed_residual_conv(x, w, positions)
    values = x.float()
    padded = torch.nn.functional.pad(values, (0, 0, 3, 0))
    windows = torch.stack([padded[:, k : k + 41] for k in range(4)], dim=-1)
    lag = torch.arange(3, -1, -1, device="cuda")
    windows = windows * (lag <= positions[..., None]).unsqueeze(-2)
    expected = residual_tap_mix(
        windows, w[:, 0].float(), values, math.sqrt(5), True
    ).to(dtype)
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    for a, b in zip(
        torch.autograd.grad(observed, (x, w), grad),
        torch.autograd.grad(expected, (x, w), grad),
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def compare_backward(observed, expected, inputs):
    gradient = torch.randn_like(observed)
    actual = (observed, *torch.autograd.grad(observed, inputs, gradient))
    reference = (expected, *torch.autograd.grad(expected, inputs, gradient))
    for value, target in zip(actual, reference, strict=True):
        torch.testing.assert_close(value, target, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("ordered", [False, True])
def test_short_convolution_fp32(ordered):
    torch.manual_seed(16)

    def random(*shape):
        return torch.randn(shape, requires_grad=True)

    residual = random(2, 11, 12)
    if ordered:
        windows, weight = random(2, 11, 12, 4), random(12, 4)
    else:
        windows, weight = random(2, 11, 3, 4, 4), random(2, 11, 3, 1, 4)
    divisor = math.sqrt(5 if ordered else 9)
    actual = residual_tap_mix(windows, weight, residual, divisor, ordered)
    reference = ((windows * weight).sum(-1).reshape_as(residual) + residual) / divisor
    compare_backward(actual, reference, (windows, weight, residual))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_interleaved_softcap(dtype):
    torch.manual_seed(43)
    gu = torch.randn(27, 18, dtype=dtype, requires_grad=True)
    weights = torch.randn(27, 1, dtype=torch.float32, requires_grad=True)
    gate, up = gu.float()[:, ::2], gu.float()[:, 1::2]
    reference = (
        4 * torch.tanh(gate / 4) * gate.sigmoid() * (25 * torch.tanh(up / 25)) * weights
    ).to(dtype)
    compare_backward(
        routed_softcapped_swiglu(gu, weights, 4.0, 25.0), reference, (gu, weights)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_routed_softcap_addresses_past_signed_32_bit_input_offset():
    if torch.cuda.mem_get_info()[0] < 8 << 30:
        pytest.skip("the full-size BF16 input and output need 6.75 GiB")
    rows, width = 131072 * 8, 1152
    gu = torch.zeros((rows, 2 * width), device="cuda", dtype=torch.bfloat16)
    gamma = torch.ones((rows, 1), device="cuda")
    probes = torch.tensor([0, 2**30 - 1, 2**30, rows * width - 1], device="cuda")
    gate = torch.tensor([1.0, 2.0, -2.0, -1.0], device="cuda", dtype=gu.dtype)
    up = torch.tensor([-1.0, 3.0, 1.0, 2.0], device="cuda", dtype=gu.dtype)
    gu.flatten()[2 * probes] = gate
    gu.flatten()[2 * probes + 1] = up
    actual = routed_softcapped_swiglu(gu, gamma, 4.0, 25.0).flatten()[probes]
    expected = 4 * (gate.float() / 4).tanh() * gate.float().sigmoid()
    expected *= 25 * (up.float() / 25).tanh()
    torch.testing.assert_close(actual, expected.to(gu.dtype), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_attention_output_gate(dtype):
    torch.manual_seed(42)
    x, g = (torch.randn(2, 12, 48, dtype=dtype, requires_grad=True) for _ in range(2))
    expected = (x.float() * g.float().sigmoid()).to(dtype)
    compare_backward(sigmoid_gated_value(x, g), expected, (x, g))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("width", [63, 1152])
def test_routed_softcap_backward_matches_interleaved_reference(width):
    torch.manual_seed(14)
    gu = torch.randn(
        37, 2 * width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    gamma = torch.randn(37, 1, device="cuda", requires_grad=True)
    gate, up = gu.float().reshape(37, width, 2).unbind(-1)
    ref = (
        ((gate / 4).tanh() * 4 * gate.sigmoid()) * ((up / 25).tanh() * 25) * gamma
    ).to(gu.dtype)
    out = routed_softcapped_swiglu(gu, gamma, 4.0, 25.0)
    grad = torch.randn_like(out)
    want = torch.autograd.grad(ref, (gu, gamma), grad)
    got = torch.autograd.grad(out, (gu, gamma), grad)
    for x, y in zip(got, want, strict=True):
        assert (x.float() - y.float()).norm() <= 1e-4 * y.float().norm()
