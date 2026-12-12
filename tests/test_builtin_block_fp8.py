"""Independent checks for native block FP8, BF16 fallback and compute-weight refresh."""

import pytest
import torch

import mlops
from mlops.block_fp8 import BlockFP8Weight
from mlops.lora.block_projection import block_projection


def encode(matrix):
    rows, cols = matrix.shape[-2:]
    scale = matrix.new_empty(
        (*matrix.shape[:-2], -(-rows // 128), -(-cols // 128)), dtype=torch.float32
    )
    raw = torch.empty_like(matrix, dtype=torch.float8_e4m3fn)
    for r in range(0, rows, 128):
        for c in range(0, cols, 128):
            values = matrix[..., r : r + 128, c : c + 128].float()
            # Match correctly rounded FP32 division. CUDA scalar division
            # can multiply by a rounded reciprocal and move an FP8 tie.
            peak = values.abs().amax((-2, -1))
            step = (peak.double() / 448).float().clamp_min(1e-12)
            scale[..., r // 128, c // 128] = step
            raw[..., r : r + 128, c : c + 128] = (
                (values / step[..., None, None]).clamp(-448, 448).to(raw.dtype)
            )
    return raw, scale


@pytest.mark.parametrize("shape", [(135, 257), (2, 3, 129, 130), (0, 129, 130)])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_requantize_updates_scales_from_each_master(shape, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    master = torch.randn(shape, device=device)
    for value in (master, master * 2.25):
        actual, scale = mlops.requantize_block_fp8(value)
        expected, ref_scale = encode(value)
        torch.testing.assert_close(scale, ref_scale, atol=0, rtol=2e-7)
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def activation_groups(x):
    for group in x.float().split(128, dim=1):
        scale = group.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 448
        yield (group / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale


def activation_tiles(x):
    return torch.cat([q.float() * s for q, s in activation_groups(x)], dim=1)


def native_projection(x, weight, scales):
    """Use PyTorch FP8 products to include the device's accumulation rounding."""
    from torch.nn.functional import ScalingType, scaled_mm

    unit = x.new_ones(1, dtype=torch.float32)
    tensor = ScalingType.TensorWise
    result = x.new_zeros((x.shape[0], weight.shape[0]), dtype=torch.float32)
    for j, (q, step) in enumerate(activation_groups(x)):
        w = weight[:, 128 * j : 128 * (j + 1)].contiguous()
        partial = scaled_mm(
            q.contiguous(), w.T, unit, tensor, unit, tensor, output_dtype=torch.float32
        )
        cols = scales[:, j].repeat_interleave(128)[: weight.shape[0]]
        result += partial * (step * cols)
    return result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("interleaved", [False, True])
def test_dynamic_activation_groups_follow_gathered_logical_columns(interleaved):
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("requires native E4M3 products")
    from mlops.kernels.block_fp8 import grouped_block_gemm

    torch.manual_seed(17)
    # Exercise a short final K group, a partial row tile, a padded stride,
    # repeated source tokens and different activation ranges in each group.
    x = torch.randn(47, 324, device="cuda", dtype=torch.bfloat16)[:, :320]
    x[:, 128:256] *= 0.01
    gather = torch.randint(0, 47, (27,), device="cuda", dtype=torch.int32)
    weight = torch.randn(2, 192, 320, device="cuda", dtype=torch.float32)
    raw, scales = encode(weight)

    # NVLink-prefetch slots can have independent payload and scale pitches.
    def pitched(tensor, padding):
        shape = tensor.shape
        backing = tensor.new_zeros((shape[0], shape[1] * shape[2] + padding))
        view = backing[:, : shape[1] * shape[2]].view(shape)
        return view.copy_(tensor)

    raw, scales = pitched(raw, 256), pitched(scales, 32)
    offsets = torch.tensor([0, 17, 27], device="cuda", dtype=torch.int32)
    out = grouped_block_gemm(
        x,
        raw,
        scales,
        offsets,
        gather=gather,
        interleaved_rows=interleaved,
        math="fp8_dynamic",
        out_dtype=torch.float32,
        block_rows=64,
        num_stages=2,
    )
    rows = x[gather.long()]
    if interleaved:
        rows = torch.cat((rows[:, ::2], rows[:, 1::2]), dim=1)
    native = torch.cat(
        (
            native_projection(rows[:17], raw[0], scales[0]),
            native_projection(rows[17:], raw[1], scales[1]),
        )
    )
    torch.testing.assert_close(out, native, atol=2e-5, rtol=1e-5)
    # Also bound the error against FP32 accumulation, including cancellation.
    rows = activation_tiles(rows)
    weights = (
        raw.float()
        * scales.repeat_interleave(128, 1).repeat_interleave(128, 2)[:, :192, :320]
    )
    expected = torch.cat((rows[:17] @ weights[0].T, rows[17:] @ weights[1].T))
    assert (out - expected).norm() / expected.norm() < 5e-4


@pytest.mark.parametrize("precision", ["bf16", "auto", "auto_block_128"])
def test_grouped_output_input_gradient_and_master_update(precision):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(31)
    master = torch.randn(4, 192, 256, device="cuda")
    raw, scales = encode(master)
    weight = torch.nn.Parameter(BlockFP8Weight(raw, scales, dtype=torch.float32))
    x = torch.randn(40, 256, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    offsets = torch.tensor([0, 9, 9, 32, 40], device="cuda", dtype=torch.int32)
    ranges = [(0, 9), (9, 9), (9, 32), (32, 40)]
    grad = torch.randn(40, 192, device="cuda", dtype=torch.bfloat16)
    dense = (
        raw.float()
        * scales.repeat_interleave(128, 1).repeat_interleave(128, 2)[:, :192, :256]
    )
    native = precision != "bf16" and torch.cuda.get_device_capability() >= (8, 9)
    fwd = activation_tiles(x.detach()) if native else x.detach().float()
    bwd = activation_tiles(grad) if native else grad.float()
    expect = torch.cat([fwd[s:t] @ w.T for (s, t), w in zip(ranges, dense)])
    expect_dx = torch.cat([bwd[s:t] @ w for (s, t), w in zip(ranges, dense)])
    expect_dw = torch.stack([grad[s:t].float().T @ x[s:t].float() for s, t in ranges])
    from mlops.dispatch.context import weight_gradients_at

    with weight_gradients_at(torch.float32):
        result = block_projection(
            x, weight, offsets, None if precision == "auto" else precision
        )
        result.backward(grad)
    for actual, reference in (
        (result, expect),
        (x.grad, expect_dx),
        (weight.grad, expect_dw),
    ):
        assert (actual.float() - reference).norm() / reference.norm() < 0.004
    previous = scales.clone()
    master.requires_grad_()
    opt = mlops.optim.AdamW(
        [master], lr=0.03, gradient_dtype=torch.float32, opt_state_dtype=torch.float32
    )
    master.grad = weight.grad
    opt.step(compute_weights={master: weight})
    expected, expected_scales = encode(master)
    assert not torch.equal(weight._scale, previous)
    torch.testing.assert_close(weight._scale, expected_scales, atol=0, rtol=2e-7)
    assert torch.equal(weight._data.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_scaled_embedding_dequantizes_selected_rows(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    weight = torch.randn(19, 128, device=device).to(torch.float8_e4m3fn)
    ids = torch.tensor([[8, 1, 8], [0, 18, 3]], device=device)
    scale = torch.tensor([0.00512], dtype=torch.bfloat16, device=device)
    expected = weight.float()[ids].bfloat16() * scale
    assert torch.equal(mlops.scaled_fp8_embedding(ids, weight, scale), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_grouped_projection_at_checkpoint_width_with_full_row_tiles():
    torch.manual_seed(12)
    raw, scales = mlops.requantize_block_fp8(torch.randn(2, 1024, 2048, device="cuda"))
    weight = BlockFP8Weight(raw, scales)
    x = torch.randn(320, 2048, device="cuda", dtype=torch.bfloat16)
    offsets = torch.tensor([0, 160, 320], dtype=torch.int32, device="cuda")
    result = block_projection(x, weight, offsets, None)
    w = weight.dequantize(dtype=torch.float32)
    ref = torch.cat([x[:160].float() @ w[0].T, x[160:].float() @ w[1].T])
    assert (result.float() - ref).norm() / ref.norm() < 0.035
