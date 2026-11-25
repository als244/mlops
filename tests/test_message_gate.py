"""Test the gate's public gradient, saved tensors and packed strided rows."""

import pytest
import torch
from torch.nn import functional as F

from mlops.message_gate import normalized_message_gate
from mlops.rms_norm import rms_gain_cast


def reference(x, m, low, fw, gw, norm, eps, dtype):
    low = low.float()
    f = F.linear(low, fw.float()).tanh()
    g = F.linear(low, gw.float()).tanh()
    return rms_gain_cast((1 - f) * x.float() + g * m, norm, eps, dtype)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("full", [False, True])
def test_gate_output_gradients_and_saved_tensors(device, full):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(73)
    width, rank = 127, 8

    # Selecting one message from four reproduces the model's interleaved row stride.
    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)

    x, m = rand(2, 11, 3, width)[:, :, 1], rand(2, 11, 4, width)[:, :, 2]
    inputs = [
        x,
        m,
        rand(2, 11, rank),
        rand(width, rank),
        rand(width, rank),
        rand(width),
    ]
    t = [v.requires_grad_(i < 3 or full) for i, v in enumerate(inputs)]
    args = (*t, 1e-6, torch.bfloat16)
    dy = rand(2, 11, 3, width)[:, :, 0]
    active = [v for v in t if v.requires_grad]
    old = reference(*args)
    grads = torch.autograd.grad(old, active, dy)
    saved = []

    def pack(value):
        saved.append((value.shape, value.dtype))
        return value

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda v: v):
        out = normalized_message_gate(*args)
    assert (x.shape, torch.float32) not in saved
    torch.testing.assert_close(out, old, rtol=0, atol=0)
    for actual, expected in zip(
        torch.autograd.grad(out, active, dy), grads, strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0.008, atol=0.00025)
    gx = torch.func.grad(
        lambda v: (normalized_message_gate(v, *args[1:]).float() * dy).sum()
    )(x)
    torch.testing.assert_close(gx, grads[0], rtol=0.008, atol=0.00025)


def test_exported_gate_replays_projections_in_backward():
    from torch.fx.experimental.proxy_tensor import make_fx

    class Gate(torch.nn.Module):
        def forward(self, state, message, low, forget, gain, norm):
            return normalized_message_gate(
                state, message, low, forget, gain, norm, 1e-6, torch.bfloat16
            )

    inputs = tuple(
        torch.randn(shape, requires_grad=True)
        for shape in [(1, 3, 16), (1, 3, 16), (1, 3, 4), (16, 4), (16, 4), (16,)]
    )
    exported = torch.export.export(Gate(), inputs, strict=False).module()
    targets = {n.target for n in exported.graph.nodes}
    assert torch.ops.mlops.normalized_message_gate.default in targets
    assert torch.ops.mlops.message_gate_backward_rows.default not in targets

    def gradients(*args):
        return torch.autograd.grad(exported(*args).sum(), args)

    grad_graph = make_fx(gradients)(*inputs)
    assert torch.ops.mlops.message_gate_backward_rows.default in {
        n.target for n in grad_graph.graph.nodes
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_fused_derivative_at_checkpoint_width():
    torch.manual_seed(27)
    rows, width, rank = 29, 2304, 64

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, device="cuda", dtype=dtype)

    x = rand(1, rows, 3, width)[:, :, 1].requires_grad_()
    m = rand(1, rows, 4, width)[:, :, 2].requires_grad_()
    low = rand(1, rows, rank, dtype=torch.float32).requires_grad_()
    fw, gw = (rand(width, rank, dtype=torch.float32) * 0.02 for _ in range(2))
    norm, dy = 1 + rand(width) * 0.02, rand(1, rows, width)
    args = (x, m, low, fw, gw, norm, 1e-6, torch.bfloat16)
    expected, actual = reference(*args), normalized_message_gate(*args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    inputs = (x, m, low)
    for a, b in zip(
        torch.autograd.grad(actual, inputs, dy),
        torch.autograd.grad(expected, inputs, dy),
        strict=True,
    ):
        error = torch.linalg.vector_norm((a.float() - b.float()).double())
        assert error <= 3e-4 * torch.linalg.vector_norm(b.double())
