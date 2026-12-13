"""Destination overloads retain functional numerics and auxiliary results."""

import pytest
import torch

import mlops.lora.linear
import mlops.providers.builtin.grouped_rms_norm
import mlops.providers.builtin.partial_rope
import mlops.providers.builtin.qwen4_streams
import mlops.providers.fla.hybrid  # noqa: F401  (register destination overloads)
from mlops.operator_metadata import operator_chunking


def cases():
    def tensor(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    yield "qwen4_stream_inject", (tensor(13, 4, 128), tensor(13, 128), tensor(13, 4))
    yield "qwen4_stream_mix", (tensor(13, 4, 128), tensor(13, 4, 1))
    yield "grouped_rms_norm_fwd", (tensor(13, 3, 64), tensor(3, 64), 1e-6, True, None)
    yield "lora_projection_add", (tensor(13, 256), tensor(13, 8), tensor(256, 8), 0.5)
    yield (
        "lora_split_projection_add",
        (tensor(13, 384), tensor(13, 16), tensor(384, 8), 0.75, [128, 256]),
    )
    yield (
        "lora_split_projection_add",
        (tensor(13, 256), tensor(13, 16), tensor(256, 8), 0.5, [96, 160]),
    )
    args = (
        tensor(13, 4, 128),
        torch.arange(13, device="cuda"),
        1e6,
        64,
        tensor(13, 64).float(),
        tensor(13, 64).float(),
    )
    yield "partial_rope_builtin_triton_fwd", args
    yield "partial_rope_builtin_triton_bwd", args
    for x in (tensor(13, 4, 128), tensor(13, 7, 128)[:, :4], tensor(13, 640)):
        yield "l2_norm_fla_fwd", (x, 1e-6)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_destination_operators():
    rules = {
        r.target.split(".")[1]: r.destination
        for r in operator_chunking()
        if r.destination
    }
    checked = set()
    for name, args in cases():
        if name == "l2_norm_fla_fwd":
            pytest.importorskip("fla")
        expected = getattr(torch.ops.mlops, name)(*args)
        first, extra = expected if isinstance(expected, tuple) else (expected, None)
        dest = first.new_full((3, *first.shape), -7)
        into = getattr(torch.ops.mlops, rules[name].split(".")[1]).default
        actual = into(dest[1], *args)
        assert torch.equal(dest[1], first)
        assert actual is None if extra is None else torch.equal(actual, extra)
        assert (dest[::2] == -7).all()
        with pytest.raises(ValueError, match="disjoint contiguous"):
            into(dest[1].float(), *args)
        with pytest.raises(ValueError, match="disjoint contiguous"):
            into(args[0], *args)
        if name not in checked:
            torch.library.opcheck(into, (dest[1].clone(), *args))
            checked.add(name)
    assert checked == rules.keys()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "width,rotated", [(256, 64), (99, 48), (32, 2), (128, 128), (2048, 1024)]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_partial_rope_matches_standalone_rotation(width, rotated, dtype):
    from mlops.kernels.rope import rope_backward, rope_forward

    x = torch.randn((35, 3, width), dtype=dtype, device="cuda")
    pos = torch.randint(0, 17, (35,), device=x.device)
    cos, sin = torch.randn(2, 17, rotated, device=x.device)
    for op, rotate in (
        (torch.ops.mlops.partial_rope_builtin_triton_fwd, rope_forward),
        (torch.ops.mlops.partial_rope_builtin_triton_bwd, rope_backward),
    ):
        expected = rotate(
            x[..., :rotated].contiguous(), pos, 1e6, cos, sin, variant="triton_table"
        )
        result = op(x, pos, 1e6, rotated, cos, sin)
        assert torch.equal(result[..., :rotated], expected)
        assert torch.equal(result[..., rotated:], x[..., rotated:])
