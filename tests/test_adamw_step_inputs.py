"""A fused step must preserve the rounded scale, optimizer state and compute copy."""

import pytest
import torch

from mlops.optim import AdamW


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "dtype,gradient_dtype,copy_dtype",
    [
        (torch.float32, torch.float32, torch.bfloat16),
        (torch.float32, torch.float32, None),
        (torch.float32, torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16, None),
        (torch.float32, torch.float32, torch.float64),
    ],
)
def test_step_inputs_match_separate_scale_and_copy(dtype, gradient_dtype, copy_dtype):
    generator = torch.Generator(device="cuda").manual_seed(52)
    initial = torch.randn(2049, device="cuda", dtype=dtype, generator=generator)
    actual = torch.nn.Parameter(initial.clone())
    expected = torch.nn.Parameter(initial.clone())
    gradient = torch.randn_like(initial, generator=generator)
    scale = torch.ones((), dtype=torch.float32)
    options = {"gradient_dtype": gradient_dtype, "opt_state_dtype": torch.float32}
    fused = AdamW([actual], **options)
    reference = AdamW([expected], **options)
    weight = initial.to(copy_dtype) if copy_dtype is not None else None
    for factor, lr in [(1.0, 0.003), (-0.37, 0.001), (0.31, 0.0), (0.0, 0.001)]:
        scale.fill_(factor)
        fused.param_groups[0]["lr"].fill_(lr)
        reference.param_groups[0]["lr"].fill_(lr)
        actual.grad = gradient.clone()
        expected.grad = gradient * scale
        if weight is not None and lr == 0:
            weight.fill_(3)
        fused.step(
            gradient_scale=scale,
            compute_weights={actual: weight} if weight is not None else None,
        )
        reference.step()
        torch.testing.assert_close(actual.grad, gradient, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for key, value in reference.state[expected].items():
            torch.testing.assert_close(fused.state[actual][key], value, rtol=0, atol=0)
        if weight is not None:
            torch.testing.assert_close(weight, expected.to(copy_dtype), rtol=0, atol=0)
