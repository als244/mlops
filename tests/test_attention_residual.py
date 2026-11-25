import pytest
import torch

from mlops.attention_residual import attention_residual
from mlops.l2_norm import l2_clip_scale
from mlops.rms_norm import rms_normalize_fp32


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
