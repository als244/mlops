"""Compressed expert GEMMs preserve checkpoint code values in both orientations."""

import pytest
import torch

from mlops.groupwise_experts import grouped_linear


@pytest.mark.parametrize("rows,width", [(3, 35), (65, 16)])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_checkpoint_dgrad_with_partial_mxfp8_block(rows, width, device):
    from mlops.groupwise_experts import checkpoint_cuda_available, native_grouped_linear

    if device == "cuda" and (
        not torch.cuda.is_available()
        or not checkpoint_cuda_available(torch.device(device), torch.float8_e4m3fn)
    ):
        pytest.skip("CUDA checkpoint MXFP8 required")
    torch.manual_seed(27)
    # Signed powers of two are exact in both quantization passes. This
    # exercises a partial final block and both CUDA row-count dispatches.
    weight = torch.randint(0, 2, (1, width, 32), device=device).float() * 2 - 1
    payload = weight.to(torch.float8_e4m3fn)
    scales = torch.full((1, width, 1), 127, dtype=torch.uint8, device=device)
    offsets = torch.tensor([0, rows], dtype=torch.int32, device=device)
    x = torch.ones(rows, 32, dtype=torch.bfloat16, device=device, requires_grad=True)
    y = native_grouped_linear(x, payload, scales, offsets)
    grad = torch.randint(0, 2, y.shape, device=device).bfloat16() * 2 - 1
    (dx,) = torch.autograd.grad(y, x, grad)
    torch.testing.assert_close(
        dx, (grad.float() @ weight[0]).bfloat16(), rtol=0, atol=0
    )


def test_checkpoint_provider_selects_by_device_and_format(monkeypatch):
    from types import SimpleNamespace

    from mlops.dispatch import explain_implementation, use_implementation
    from mlops.providers.builtin import groupwise_experts

    monkeypatch.setattr(groupwise_experts, "_TRITON_AVAILABLE", True)
    activation = SimpleNamespace(is_cuda=True, device=torch.device("cuda"))
    payload = SimpleNamespace(dtype=torch.uint8)
    operation = "microscaled_expert_linear"
    for cc, expected in [((8, 6), None), ((9, 0), "sm90"), ((12, 0), "sm120")]:
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda _device, selected=cc: selected
        )
        selected = explain_implementation(operation, activation, payload).selected
        assert selected == (
            None if expected is None else f"builtin.{operation}.{expected}"
        )
        assert groupwise_experts.checkpoint_cuda_available(
            activation.device, payload.dtype, allow_software_fp4=False
        ) == (cc >= (10, 0))
        assert groupwise_experts.checkpoint_cuda_available(
            activation.device, torch.float8_e4m3fn, allow_software_fp4=False
        ) == (cc >= (8, 9))
    with use_implementation(operation, f"builtin.{operation}.sm120_block_scaled"):
        assert explain_implementation(operation, activation, payload).selected.endswith(
            ".sm120_block_scaled"
        )
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (9, 0))
        assert explain_implementation(operation, activation, payload).selected is None
    assert explain_implementation(operation, torch.empty(0), payload).selected.endswith(
        ".composed"
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (8, 9))
    assert not groupwise_experts.checkpoint_cuda_available(
        activation.device, torch.uint8
    )
    assert groupwise_experts.checkpoint_cuda_available(
        activation.device, torch.float8_e4m3fn
    )


@pytest.mark.parametrize("format", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_ragged_segments_and_input_gradient_match_decoded_weights(
    device, format, monkeypatch
):
    if device == "cuda":
        from mlops.kernels import groupwise_experts

        # Exercise several scratch reuses and a partial final output slice.
        monkeypatch.setattr(groupwise_experts, "_DECODE_WORKSPACE_BYTES", 4096)
    torch.manual_seed(123)
    e, n, k = 3, 63, 64
    if format == "nvfp4":
        codes = torch.randint(0, 16, (e, n, k), device=device, dtype=torch.uint8)
        payload = codes[..., 0::2] | (codes[..., 1::2] << 4)
        scales = (torch.rand(e, n, k // 16, device=device) + 0.1).to(
            torch.float8_e4m3fn
        )
        factor = torch.rand(2 * e, device=device)[::2]
        magnitudes = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device
        )
        w = magnitudes[(codes & 7).long()] * torch.where(codes < 8, 1, -1)
        w = w * scales.float().repeat_interleave(16, dim=-1) * factor[:, None, None]
    else:
        payload = torch.randn(e, n, k, device=device).to(torch.float8_e4m3fn)
        scales = torch.randint(
            124, 129, (e, n, k // 32), device=device, dtype=torch.uint8
        )
        factor = None
        w = torch.ldexp(
            payload.float(), (scales.int() - 127).repeat_interleave(32, dim=-1)
        )
    offsets = torch.tensor([0, 0, 2, 0, 2, 0, 7, 0], dtype=torch.int32, device=device)[
        ::2
    ]
    x = torch.randn(7, k, device=device, dtype=torch.bfloat16, requires_grad=True)
    clone = x.detach().requires_grad_()
    weight = w.bfloat16()
    expected = torch.cat((clone[:2] @ weight[0].T, clone[2:] @ weight[2].T))
    actual = grouped_linear(x, payload, scales, offsets, factor)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn(n, 7, device=device, dtype=x.dtype).T
    expected.backward(grad)
    actual.backward(grad)
    torch.testing.assert_close(x.grad, clone.grad)
    empty = grouped_linear(x[:0], payload, scales, torch.zeros_like(offsets), factor)
    assert empty.shape == (0, n)


@pytest.mark.parametrize("fp4", [True, False])
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 12,
    reason="Chicago native Blackwell gate",
)
def test_native_activation_codes_projection_and_stochastic_input_gradient(fp4):
    from mlops import microscaling
    from mlops.groupwise_experts import native_grouped_linear
    from mlops.kernels.microscaling.product import quantize

    torch.manual_seed(117)
    e, n, k, m = 3, 96, 128, 11
    x = torch.randn(m, k).bfloat16()
    x[0].zero_()
    x[1, :16] *= 80
    x[2, -1] = 2048
    reference = (microscaling.nvfp4 if fp4 else microscaling.mxfp8)(x)
    encoded = quantize(x.cuda(), fp4)
    for expected, actual in zip(reference, encoded[: len(reference)], strict=True):
        torch.testing.assert_close(
            actual.cpu().view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0
        )
    payload = (
        torch.randint(256, (e, n, k // 2), dtype=torch.uint8)
        if fp4
        else torch.randn(e, n, k).to(torch.float8_e4m3fn)
    )
    scales = (
        torch.rand(e, n, k // 16).to(torch.float8_e4m3fn)
        if fp4
        else torch.randint(120, 128, (e, n, k // 32), dtype=torch.uint8)
    )
    amax, den = (torch.rand(e), torch.tensor([21.63])) if fp4 else (None, None)
    offsets = torch.tensor([0, 2, 2, m], dtype=torch.int32)
    args = (payload, scales, offsets, amax, den)
    inp = x.cuda().requires_grad_()
    y = native_grouped_linear(inp, *(a.cuda() if a is not None else None for a in args))
    torch.testing.assert_close(
        y.cpu(), native_grouped_linear(x, *args), rtol=0.008, atol=0.008
    )
    # Compare the expected DGRAD to an independent FP32 projection with MXFP8
    # cotangents. Requantizing transposed weights should be unbiased across draws.
    cot = torch.randn(m, n).bfloat16()
    g, s = microscaling.mxfp8(cot)
    dy = g.float() * microscaling.power_of_two(s).repeat_interleave(32, -1)
    if fp4:
        codes = torch.stack([payload & 15, payload >> 4], -1).flatten(-2)
        levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6.0])
        weight = (
            levels[(codes & 7).long()]
            * torch.where(codes < 8, 1, -1)
            * scales.float().repeat_interleave(16, -1)
            * (amax / den)[:, None, None]
        )
    else:
        weight = payload.float() * microscaling.power_of_two(scales).repeat_interleave(
            32, -1
        )
    exact = torch.cat((dy[:2] @ weight[0], dy[2:] @ weight[2]))
    samples = torch.stack(
        [
            torch.autograd.grad(y, inp, cot.cuda(), retain_graph=True)[0].float().cpu()
            for _ in range(32)
        ]
    )
    assert (samples.mean(0) - exact).norm() / exact.norm() < 0.012
    if fp4:
        assert (samples[0] != samples[1]).any()
    assert torch.isfinite(samples).all()


@pytest.mark.parametrize("fp4", [True, False])
@pytest.mark.parametrize("keep_rows", [True, False])
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((9, 0), (12, 0)),
    reason="requires a registered routed CUDA provider",
)
def test_checkpoint_dispatch_matches_separate_gather_with_and_without_expert_lora(
    fp4, keep_rows
):
    from mlops.dispatch import use_implementation
    from mlops.groupwise_experts import routed_native_grouped_linear
    from mlops.kernels.microscaling.product import quantize
    from mlops.providers.routed_rows import layout

    torch.manual_seed(173)
    dev = "cuda"
    rows, width, experts = 7, 96, 3
    tokens = torch.randn(
        width, rows, device=dev, dtype=torch.bfloat16
    ).T.requires_grad_()
    ids = torch.tensor(
        [[0, 2], [2, 0], [2, 0], [0, 2], [0, 2], [2, 0], [0, 2]], device=dev
    )
    order, offsets, slots = layout(ids, experts)
    order = torch.stack((order, order), dim=-1)[:, 0]
    slots = slots.T.contiguous().T
    if fp4:
        bank = torch.randint(
            256, (experts, 64, width // 2), device=dev, dtype=torch.uint8
        )
        scales = torch.rand(experts, 64, width // 16, device=dev).to(
            torch.float8_e4m3fn
        )
        extra = (torch.rand(experts, device=dev), torch.ones(1, device=dev))
    else:
        bank = torch.randn(experts, 64, width, device=dev).to(torch.float8_e4m3fn)
        scales = torch.randint(
            122, 130, (experts, 64, width // 32), device=dev, dtype=torch.uint8
        )
        extra = ()
    args = (tokens, order, slots, bank, scales, offsets, *extra)
    separate = tokens.detach().index_select(0, order.long() // 2)
    scratch = torch.empty_like(separate) if keep_rows else None
    reference_codes = quantize(separate, fp4)
    fused_codes = quantize(tokens.detach(), fp4, order=order, routed=scratch, top_k=2)
    for actual, expected in zip(fused_codes, reference_codes, strict=True):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    if keep_rows:
        assert torch.equal(scratch, separate)
    with use_implementation(
        "microscaled_expert_linear", "builtin.microscaled_expert_linear.composed"
    ):
        ref_rows, ref_y = routed_native_grouped_linear(*args, keep_rows=keep_rows)
    out_rows, y = routed_native_grouped_linear(*args, keep_rows=keep_rows)
    assert torch.equal(y, ref_y)
    dy = torch.randn_like(y)
    if keep_rows:
        assert torch.equal(out_rows, ref_rows)
        drows = torch.randn_like(out_rows)
        expected_row_grad = torch.autograd.grad(
            ref_rows, tokens, drows, retain_graph=True
        )[0]
        rng = torch.cuda.get_rng_state()
        assert torch.equal(
            torch.autograd.grad(out_rows, tokens, drows, retain_graph=True)[0],
            expected_row_grad,
        )
        assert torch.equal(torch.cuda.get_rng_state(), rng)
        expected_targets, targets, grads = (ref_rows, ref_y), (out_rows, y), (drows, dy)
    else:
        assert out_rows is ref_rows is None
        expected_targets, targets, grads = (ref_y,), (y,), (dy,)
    torch.cuda.manual_seed(193)
    ref_dx = torch.autograd.grad(expected_targets, tokens, grads)[0]
    expected_rng = torch.cuda.get_rng_state()
    torch.cuda.manual_seed(193)
    dx = torch.autograd.grad(targets, tokens, grads)[0]
    assert torch.equal(ref_dx, dx)
    assert torch.equal(torch.cuda.get_rng_state(), expected_rng)
    if not keep_rows:
        return
    a = torch.randn(
        experts, 2, width, device=dev, dtype=tokens.dtype, requires_grad=True
    )
    low, base = routed_native_grouped_linear(*args, adapter=a)
    with use_implementation(
        "microscaled_expert_linear", "builtin.microscaled_expert_linear.composed"
    ):
        ref_low, ref_base = routed_native_grouped_linear(*args, adapter=a)
    assert low.shape == (order.numel(), 2) and torch.equal(low, ref_low)
    assert torch.equal(base, ref_base)
    dlow = torch.randn_like(low)
    for outputs, expected, tangents in [
        ((low, base), (ref_low, ref_base), (dlow, dy)),
        ((low,), (ref_low,), (dlow,)),
        ((base,), (ref_base,), (dy,)),
    ]:
        torch.cuda.manual_seed(294)
        ref_grads = torch.autograd.grad(
            expected, (tokens, a), tangents, retain_graph=True, allow_unused=True
        )
        rng = torch.cuda.get_rng_state()
        torch.cuda.manual_seed(294)
        grads = torch.autograd.grad(
            outputs, (tokens, a), tangents, retain_graph=True, allow_unused=True
        )
        assert torch.equal(rng, torch.cuda.get_rng_state())
        for g, ref in zip(grads, ref_grads, strict=True):
            assert (g is ref is None) or torch.equal(g, ref)


@pytest.mark.parametrize("fp4", [False, True])
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="the checkpoint DGRAD recipe requires hardware E4M3 conversion",
)
def test_large_ragged_expert_dgrad_reuses_the_same_stochastic_draw(fp4, monkeypatch):
    from mlops.kernels import groupwise_experts
    from mlops.kernels.groupwise_experts import grouped_product
    from mlops.providers.builtin.groupwise_experts import _mx_dgrad

    torch.manual_seed(174)
    e, k, n, rows = 4, 96, 160, 305
    device = "cuda"
    if fp4:
        payload = torch.randint(256, (e, k, n // 2), device=device, dtype=torch.uint8)
        scales = torch.rand(e, k, n // 16, device=device).to(torch.float8_e4m3fn)
        factor = torch.rand(e, device=device)
    else:
        payload = torch.randn(e, k, n, device=device).to(torch.float8_e4m3fn)
        scales = torch.randint(
            120, 128, (e, k, n // 32), device=device, dtype=torch.uint8
        )
        factor = None
    grad = torch.randn(k, rows, device=device, dtype=torch.bfloat16).T
    offsets = torch.tensor([0, 1, 1, 250, rows], device=device, dtype=torch.int32)
    for draw in (307, 424):
        seed = torch.tensor(draw, device=device)
        expected = grouped_product(
            grad, payload, scales, offsets, factor, True, seed=seed
        )
        actual = _mx_dgrad(grad, payload, scales, offsets, factor, seed)
        torch.testing.assert_close(actual, expected)
        with monkeypatch.context() as patch:
            patch.setattr(groupwise_experts, "_DGRAD_CHUNK_ROWS", 101)
            chunked = _mx_dgrad(grad, payload, scales, offsets, factor, seed)
        assert torch.equal(actual, chunked)


@pytest.mark.parametrize("fp4", [False, True])
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="native block-scaled DGRAD is selected on SM120",
)
def test_stochastic_transpose_packing_preserves_values_and_seed(fp4):
    from mlops.kernels.groupwise_experts import _dgrad_bank, prequantized_dgrad
    from mlops.microscaling import power_of_two

    torch.manual_seed(4356)
    experts, k, n = 3, 96, 160
    rows = 257
    offsets = torch.tensor([0, 13, 13, rows], device="cuda", dtype=torch.int32)
    grad = torch.zeros(rows, k, device="cuda", dtype=torch.bfloat16)
    row = torch.arange(rows, device="cuda")
    column = row % k
    # Each row selects one signed, power-of-two-scaled weight exactly. This
    # checks the packed GEMM's orientation, routing and exponents independently
    # of the accumulation order a particular matrix instruction uses.
    grad[row, column] = torch.where(row % 2 == 0, 2.0, -0.5).to(grad.dtype)
    expert = torch.bucketize(row, offsets[1:], right=True)
    if fp4:
        payload = torch.randint(
            256, (experts, k, n // 2), device="cuda", dtype=torch.uint8
        )
        scales = torch.rand(experts, k, n // 16, device="cuda").to(torch.float8_e4m3fn)
        factor = torch.rand(experts, device="cuda")
    else:
        payload = torch.randn(experts, k, n, device="cuda").to(torch.float8_e4m3fn)
        scales = torch.randint(
            119, 129, (experts, k, n // 32), device="cuda", dtype=torch.uint8
        )
        factor = None
    # An all-zero block and partial K/N tiles exercise the scale and store masks.
    payload[:, :32, :16] = 0
    draws = []
    for seed in (19, 83):
        args = grad, payload, scales, factor, torch.tensor(seed, device="cuda")
        ordinary, _ = _dgrad_bank(*args, False)
        codes, exponents = _dgrad_bank(*args, True)
        unpacked = codes.float().unflatten(-1, (-1, 32)) * power_of_two(
            exponents
        ).unsqueeze(-1)
        assert torch.equal(unpacked.flatten(-2).transpose(1, 2), ordinary)
        assert codes.nbytes + exponents.nbytes == ordinary.numel() * 33 // 32
        actual = prequantized_dgrad(
            grad, payload, scales, offsets, factor, args[-1], block_scaled=True
        )
        expected = ordinary[expert, column] * grad[row, column, None]
        assert torch.equal(actual, expected)
        draws.append(codes.view(torch.uint8))
    assert not torch.equal(*draws)
