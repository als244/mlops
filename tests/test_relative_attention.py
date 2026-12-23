import pytest
import torch

from mlops.relative_attention import relative_gqa_fused, relative_gqa_query_blocks


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("extra_head", ["value", "sink"])
def test_relative_attention_rejects_unmatched_heads_before_slicing(device, extra_head):
    from mlops.projected_relative_attention import projected_relative_gqa

    q = torch.ones(1, 4, 3, 16, device=device)
    k = q[:, :2]
    v = q[:, :3] if extra_head == "value" else k
    sink = torch.zeros(1, 4 + (extra_head == "sink"), 3, 1, device=device)
    positions = torch.arange(3, device=device)[None]
    features = q[..., :2]
    projection = torch.ones(2, 7, device=device)
    with pytest.raises(ValueError, match="geometry"):
        projected_relative_gqa(q, k, v, features, projection, sink, positions, 0, 1)
    with pytest.raises(ValueError, match="geometry"):
        relative_gqa_query_blocks(q, k, v, features @ projection, sink, positions, 0, 2)


def dense_relative_attention(q, k, v, profile, sink, positions, window):
    tokens = q.shape[2]
    i = torch.arange(tokens, device=q.device)
    age = i[:, None] - i[None, :]
    copies = q.shape[1] // k.shape[1]
    scores = (q @ k.repeat_interleave(copies, 1).transpose(-1, -2)) * q.shape[
        -1
    ] ** -0.5
    extent = profile.shape[-1]
    bias = profile.gather(-1, age.clamp(0, extent - 1).expand_as(scores))
    scores = scores + bias.masked_fill((age < 0) | (age >= extent), 0)
    visible = (age >= 0) & (age <= positions[:, None, :, None])
    if window:
        visible &= age < window
    logits = torch.cat([scores.masked_fill(~visible, -torch.inf), sink], dim=-1)
    prob = logits.float().softmax(dim=-1)[..., :-1].to(q.dtype)
    return prob @ v.repeat_interleave(copies, 1)


@pytest.mark.parametrize("window", [0, 5])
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
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_query_blocks_match_dense_across_packed_boundaries_and_tail(
    window, device, dtype
):
    torch.manual_seed(1181)

    def operand(*shape):
        return torch.randn(*shape, device=device, dtype=dtype, requires_grad=True)

    q, k, v = operand(2, 4, 17, 12), operand(2, 2, 17, 12), operand(2, 2, 17, 12)
    profiles, sink = operand(2, 4, 17, 7), operand(2, 4, 17, 1)
    positions = torch.tensor(
        [[*range(7), *range(10)], [*range(9), *range(8)]], device=device
    )
    args = (q, k, v, profiles, sink, positions, window)
    expected = dense_relative_attention(*args)
    actual = relative_gqa_query_blocks(*args, 6)
    grad = torch.randn_like(actual)
    inputs = (q, k, v, profiles, sink)
    # Both the block boundary (6) and a document boundary lie inside a length-five window.
    for observed, reference in zip(
        (actual, *torch.autograd.grad(actual, inputs, grad)),
        (expected, *torch.autograd.grad(expected, inputs, grad)),
        strict=True,
    ):
        torch.testing.assert_close(
            observed,
            reference,
            rtol=2e-5 if dtype == torch.float32 else 8e-3,
            atol=1e-6 if dtype == torch.float32 else 8e-3,
        )


@pytest.mark.parametrize("window", [0, 60])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_learned_sink_bias_and_packed_tail(window):
    torch.manual_seed(339)
    tokens = 267

    def operand(heads, width):
        return (
            torch.randn(1, tokens, heads, width, device="cuda", dtype=torch.bfloat16)
            .transpose(1, 2)
            .requires_grad_()
        )

    inputs = (
        operand(4, 32),
        operand(2, 32),
        operand(2, 32),
        operand(4, 67),
        operand(4, 1),
    )
    positions = torch.cat([torch.arange(113), torch.arange(tokens - 113)], dim=0)[
        None
    ].cuda()
    actual = relative_gqa_fused(*inputs, positions, window)
    dense = dense_relative_attention(*inputs, positions, window)
    cotangent = torch.randn_like(dense)
    for x, y in zip(
        (actual, *torch.autograd.grad(actual, inputs, cotangent)),
        (dense, *torch.autograd.grad(dense, inputs, cotangent)),
        strict=True,
    ):
        assert (x.float() - y.float()).norm() / y.float().norm() < 0.012
    changed = inputs[2].detach().clone()
    changed[:, :, :113] = 55
    other = relative_gqa_fused(
        inputs[0], inputs[1], changed, *inputs[3:], positions, window
    )
    assert torch.equal(actual[:, :, 113:], other[:, :, 113:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_tile_bounds_include_a_later_query_with_a_longer_lookback():
    torch.manual_seed(218)
    tokens = 257

    def operand(heads, width):
        return torch.randn(
            2,
            heads,
            tokens,
            width,
            device="cuda",
            dtype=torch.float16,
            requires_grad=True,
        )

    inputs = (
        operand(4, 32),
        operand(2, 32),
        operand(2, 32),
        operand(4, 67),
        operand(4, 1),
    )
    # Query 237 reaches back into the first tile after several resets.
    # The negative positions in the other batch row see only the sink.
    positions = torch.zeros(2, 2 * tokens, dtype=torch.int64, device="cuda")[:, ::2]
    positions[0] = torch.arange(tokens, device="cuda") % 64
    positions[0, 237] = torch.iinfo(torch.int64).max
    positions[1] = torch.arange(tokens, device="cuda") % 41
    positions[1, 64:97] = torch.iinfo(torch.int64).min
    actual = relative_gqa_fused(*inputs, positions, 0)
    expected = dense_relative_attention(*inputs, positions, 0)
    grad = torch.randn_like(actual)
    grad[0, :, :237] = 0
    grad[0, :, 238:] = 0
    for observed, reference in zip(
        (actual, *torch.autograd.grad(actual, inputs, grad)),
        (expected, *torch.autograd.grad(expected, inputs, grad)),
        strict=True,
    ):
        torch.testing.assert_close(observed, reference, rtol=0.003, atol=0.002)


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
def test_profile_gradient_feeds_token_major_projection_without_copy(device):
    from torch._subclasses.fake_tensor import FakeTensorMode

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    batch, heads, tokens, extent = 2, 4, 17, 9

    def operand(h, width):
        return torch.randn(batch, h, tokens, width, dtype=dtype, device=device)

    q, k, v = operand(heads, 16), operand(2, 16), operand(2, 16)
    profile, sink = operand(heads, extent), operand(heads, 1)
    positions = (torch.arange(tokens, device=device) % 11).repeat(batch, 1)
    args = (q, q, k, v, profile, sink, positions)
    for op, limits in (
        (torch.ops.mlops.relative_gqa_query_blocks_backward, (7, 5)),
        (torch.ops.mlops.relative_gqa_fused_backward, (7,)),
    ):
        previous = op(*args, *limits)[3]
        assert previous.is_contiguous()
        dp = op(*args, *limits, True)[3]
        torch.testing.assert_close(dp, previous)
        with FakeTensorMode() as mode:
            fake_dp = op(*(mode.from_tensor(x) for x in args), *limits, True)[3]
        assert fake_dp.stride() == dp.stride()
        rows = dp.transpose(1, 2).view(batch * tokens * heads, extent)
        assert rows.is_contiguous()
        assert rows.data_ptr() == dp.data_ptr()


@pytest.mark.parametrize("window", [0, 9])
@pytest.mark.parametrize("train_projection", [True, False])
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
def test_projected_head_chunks_match_full_profile(window, train_projection, device):
    from mlops.projected_relative_attention import projected_relative_gqa

    torch.manual_seed(4)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    def operand(shape):
        return (torch.randn(shape, device=device, dtype=dtype) * 0.25).requires_grad_()

    batch, tokens = 2, 41
    q = operand((batch, 6, tokens, 16))
    k, v = (operand((batch, 3, tokens, 16)) for _ in range(2))
    features = operand((batch, tokens, 6, 4)).transpose(1, 2)
    projection = operand((4, 17)).requires_grad_(train_projection)
    sink = operand((batch, 6, tokens, 1))
    positions = torch.stack([torch.arange(tokens) % 13, torch.arange(tokens) % 22]).to(
        device
    )
    full = relative_gqa_fused(q, k, v, features @ projection, sink, positions, window)
    bounded = projected_relative_gqa(
        q, k, v, features, projection, sink, positions, window, 2
    )
    cotangent = torch.randn_like(full)
    operands = [x for x in (q, k, v, features, projection, sink) if x.requires_grad]
    reference = torch.autograd.grad(full, operands, cotangent)
    actual = torch.autograd.grad(bounded, operands, cotangent)
    for x, y in zip((full, *reference), (bounded, *actual), strict=True):
        torch.testing.assert_close(
            x,
            y,
            rtol=0.012 if dtype == torch.bfloat16 else 1e-4,
            atol=0.002 if dtype == torch.bfloat16 else 1e-5,
        )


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
@pytest.mark.parametrize("window", [4, 64, 129])
def test_window_prefix_has_no_query_or_sink_history(device, window):
    torch.manual_seed(73)
    rows = 97
    offset = window - 1
    total = rows + offset
    dtype = torch.float32 if device == "cpu" else torch.bfloat16

    def data(h, d):
        return torch.randn(
            1, h, total, d, device=device, dtype=dtype, requires_grad=True
        )

    tensors = (data(4, 32), data(2, 32), data(2, 32), data(4, window), data(4, 1))
    positions = torch.arange(total, device=device).view(1, -1)
    positions[:, offset + 21 :] -= offset + 21
    reference = dense_relative_attention(*tensors, positions, window)[:, :, offset:]
    q, k, v, profile, sink = tensors
    actual = relative_gqa_fused(
        q[:, :, offset:],
        k,
        v,
        profile[:, :, offset:],
        sink[:, :, offset:],
        positions[:, offset:],
        window,
    )
    grad = torch.randn_like(actual)
    expected = torch.autograd.grad(reference, tensors, grad)
    result = torch.autograd.grad(actual, tensors, grad)
    eps = 0.03 if device == "cuda" else 1e-5
    for a, b in zip((actual, *result), (reference, *expected), strict=True):
        torch.testing.assert_close(a, b, atol=eps, rtol=eps)
