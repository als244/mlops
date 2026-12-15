"""Packed encoder isolation and decoder position contracts."""

import itertools

import pytest
import torch
from torch.nn import functional as F

import mlops


def test_interleaved_uses_three_axes_and_both_halves():
    table = torch.arange(8 * 32).reshape(8, 32).repeat(1, 2).float()
    positions = torch.tensor(
        [[0, 1, 2, 1], [0, 1, 3, 1], [0, 2, 1, 1]], dtype=torch.int32
    )
    cos, sin = mlops.interleaved_rope_tables(table, -table, positions, (11, 11, 10))
    expected = table[positions[0]].clone()
    for i, count in ((1, 11), (2, 10)):
        for offset in (0, 32):
            section = slice(offset + i, offset + count * 3, 3)
            expected[:, section] = table[positions[i]][:, section]
    assert torch.equal(expected, cos)
    assert torch.equal(-expected, sin)
    with pytest.raises(ValueError, match="interleaved"):
        mlops.interleaved_rope_tables(table, table, positions, (12, 10, 10))


def _reference(x, phase, pairwise):
    if pairwise:
        z = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    else:
        z = torch.complex(*x.float().chunk(2, dim=-1))
    rot = z * torch.polar(torch.ones_like(phase), phase)[:, None]
    if pairwise:
        return torch.view_as_real(rot).flatten(-2).to(x.dtype)
    return torch.cat((rot.real, rot.imag), dim=-1).to(x.dtype)


@pytest.mark.gpu
@pytest.mark.parametrize("width,pairwise", [(64, True), (64, False), (72, False)])
def test_vision_attention_packed_forward_and_gradients(width, pairwise):
    rng = torch.Generator(device="cuda").manual_seed(1923)
    offsets = [0, 13, 41, 52, 52]
    q, k, v = [
        torch.randn(
            52,
            4,
            width,
            generator=rng,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        for _ in range(3)
    ]
    phase = torch.randn(52, width // 2, generator=rng, device="cuda")
    cu = torch.tensor(offsets, device="cuda", dtype=torch.int32)

    def apply(key, value):
        return mlops.vision_attention(
            q, key, value, phase.cos(), phase.sin(), cu, 28, pairwise=pairwise
        )

    out = apply(k, v)
    qq, kk = (_reference(a, phase, pairwise) for a in (q, k))
    pieces = []
    for a, b in itertools.pairwise(offsets):
        if b > a:
            query, key, value = (u[a:b].float().transpose(0, 1) for u in (qq, kk, v))
            pieces.append(
                F.scaled_dot_product_attention(query, key, value).transpose(0, 1)
            )
    ref = torch.cat(pieces)

    def check(x, y):
        assert (x.float() - y.float()).norm() < 0.012 * y.float().norm()

    check(out, ref)
    delta = torch.randn_like(out)
    for x, y in zip(
        torch.autograd.grad(out, (q, k, v), delta),
        torch.autograd.grad(ref, (q, k, v), delta.float()),
        strict=True,
    ):
        check(x, y)
    with torch.no_grad():
        changed = v.clone()
        changed[13:41] = 0
        after = apply(k, changed)
        assert torch.equal(out[:13], after[:13])
        assert torch.equal(out[41:], after[41:])
        assert not after[13:41].count_nonzero()


@pytest.mark.parametrize("causal", [True, False])
def test_native_packed_mask_matches_separate_documents(causal):
    rng = torch.Generator().manual_seed(23)
    q, k, v = [
        torch.randn(9, h, 8, generator=rng, requires_grad=True) for h in (4, 2, 2)
    ]
    lengths = torch.tensor([0, 2, 2, 9, 9], dtype=torch.int32)
    out = mlops.flash_attention(q, k, v, lengths, 7, causal=causal)
    separate = []
    for start, stop in [(0, 2), (2, 9)]:
        separate.append(
            F.scaled_dot_product_attention(
                q[start:stop].transpose(0, 1),
                k[start:stop].repeat_interleave(2, 1).transpose(0, 1),
                v[start:stop].repeat_interleave(2, 1).transpose(0, 1),
                is_causal=causal,
            ).transpose(0, 1)
        )
    ref = torch.cat(separate)
    torch.testing.assert_close(out, ref)
    grad = torch.randn(out.shape, generator=rng)
    torch.testing.assert_close(
        torch.autograd.grad(out, (q, k, v), grad),
        torch.autograd.grad(ref, (q, k, v), grad),
    )
