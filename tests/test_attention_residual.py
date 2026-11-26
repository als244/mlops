import pytest
import torch

from mlops.attention_residual import attention_residual, attention_residual_streams
from mlops.l2_norm import l2_clip_scale
from mlops.rms_norm import rms_normalize_fp32


@pytest.mark.parametrize("device", ["cpu", "meta", "cuda"])
def test_residual_query_width_matches_in_stacked_and_stream_forms(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    states = torch.ones(3, 2, 16, device=device)
    for shape in ((17,), (2, 8)):
        query = torch.ones(shape, device=device)
        with pytest.raises(ValueError, match="feature width"):
            attention_residual(states, query)
        with pytest.raises(ValueError, match="feature width"):
            attention_residual_streams(list(states.unbind(-2)), query)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_l2_clip_scale_and_vjp_for_zero_unclipped_and_clipped_vectors(dtype):
    x = torch.tensor(
        [[0.0, 0.0], [0.125, -0.25], [3.0, -4.0]], dtype=dtype, requires_grad=True
    )
    length = torch.linalg.vector_norm(x.float(), dim=-1, keepdim=True)
    expected = (2.0 / (length + 1e-6)).clamp(max=1.0)
    result = l2_clip_scale(x, 2.0)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    grad = torch.tensor([[0.7], [-0.1], [1.4]])
    torch.testing.assert_close(
        torch.autograd.grad(result, x, grad)[0],
        torch.autograd.grad(expected, x, grad)[0],
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fp32_normalization_preserves_output_precision_and_input_gradient(dtype):
    rng = torch.Generator().manual_seed(13)
    x = torch.randn(3, 5, 48, generator=rng).to(dtype).requires_grad_()
    actual = rms_normalize_fp32(x, 1e-5)
    reference = torch.nn.functional.rms_norm(x.float(), (48,), eps=1e-5)
    torch.testing.assert_close(actual, reference)
    grad = torch.randn(actual.shape, generator=rng)
    (dx,) = torch.autograd.grad(actual, x, grad)
    (expected,) = torch.autograd.grad(reference, x, grad)
    torch.testing.assert_close(dx, expected)


@pytest.mark.parametrize("queries", [1, 3, 4])
@pytest.mark.parametrize("query_grad", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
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
def test_attention_residual_matches_normalized_mixture_and_vjp(
    queries, query_grad, dtype, device
):
    rng = torch.Generator(device=device).manual_seed(17)
    width = 2304 if device == "cuda" else 32
    states = (
        torch.randn(2, 5, 3, width, device=device, generator=rng)
        .to(dtype)
        .requires_grad_()
    )
    shape = (width,) if queries == 1 else (queries, width)
    query = torch.randn(shape, device=device, generator=rng, requires_grad=query_grad)
    fp32_states = states.detach().float().requires_grad_()
    x = torch.nn.functional.rms_norm(fp32_states, (width,), eps=1e-6)
    logits = torch.einsum("...sh,qh->...qs", x, query.view(-1, width))
    expected = torch.einsum("...qs,...sh->...qh", (logits * width**-0.5).softmax(-1), x)
    with torch.autocast(device, dtype=torch.bfloat16):
        actual = attention_residual(states, query)

    def check_stored(result, reference, storage_dtype):
        assert result.dtype == storage_dtype
        if storage_dtype == torch.bfloat16:
            # Allow one final round-to-nearest and FP32 reduction-order differences.
            torch.testing.assert_close(result.float(), reference, rtol=2**-8, atol=3e-6)
        else:
            torch.testing.assert_close(result, reference)

    check_stored(actual, expected, dtype)
    changed = states.detach().clone()
    changed[:, :3] *= -3
    assert torch.equal(attention_residual(changed, query)[:, 3:], actual[:, 3:])
    upstream = torch.randn(actual.shape, generator=rng, device=device).to(dtype)
    inputs = (states, query) if query_grad else (states,)
    reference_inputs = (fp32_states, query) if query_grad else (fp32_states,)
    gradients = torch.autograd.grad(actual, inputs, upstream)
    references = torch.autograd.grad(expected, reference_inputs, upstream.float())
    for grad, ref, operand in zip(gradients, references, inputs, strict=True):
        check_stored(grad, ref, operand.dtype)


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
@pytest.mark.parametrize(
    "blocks,nq,frozen_query", [(1, 1, False), (5, 3, True), (8, 4, False), (9, 1, True)]
)
def test_separate_streams_match_packed_values_and_requested_gradients(
    device, blocks, nq, frozen_query
):
    rng = torch.Generator(device=device).manual_seed(71)
    width = 2304 if device == "cuda" else 35
    streams = [
        torch.randn(2, 7, width, device=device, generator=rng)
        .bfloat16()
        .requires_grad_(i % 2 == 0)
        for i in range(blocks)
    ]
    q = torch.randn(
        nq, width, device=device, generator=rng, requires_grad=not frozen_query
    )
    actual = attention_residual_streams(streams, q)
    expected = attention_residual(torch.stack(streams, -2), q)
    torch.testing.assert_close(actual, expected)
    g = torch.randn_like(actual)
    targets = [t for t in (*streams, q) if t.requires_grad]
    for got, ref in zip(
        torch.autograd.grad(actual, targets, g),
        torch.autograd.grad(expected, targets, g),
        strict=True,
    ):
        torch.testing.assert_close(got, ref)


def test_separate_streams_handle_views_shared_states_and_query_only_grad():
    bank = torch.randn(3, 5, 64, dtype=torch.bfloat16)
    x = bank[..., ::2]
    q = torch.randn(32, requires_grad=True)
    streams = [x, bank[..., 1::2], x]
    actual = attention_residual_streams(streams, q, 1e-5)
    expected = attention_residual(torch.stack(streams, -2), q, 1e-5)
    seed = torch.randn_like(actual)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, q, seed), torch.autograd.grad(expected, q, seed)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_separate_streams_read_strided_and_broadcast_cotangents():
    x = torch.randn(1, 23, 96, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(3, 96, device="cuda")
    y = attention_residual_streams([x, x], q, 1e-5)
    for seed in (
        torch.randn_like(y[..., :1]).expand_as(y),
        torch.randn_like(y.transpose(-1, -2)).contiguous().transpose(-1, -2),
    ):
        result = torch.autograd.grad(y, x, seed, retain_graph=True)[0]
        expected = torch.autograd.grad(y, x, seed.contiguous(), retain_graph=True)[0]
        torch.testing.assert_close(result, expected)
