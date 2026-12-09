"""Selected block GQA against dense masked SDPA and explicit index scoring."""

import pytest
import torch
from torch.nn import functional as F

from mlops import select_compressed_blocks, selected_block_attention


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_compressed_selection_restarts_at_packed_boundaries_and_breaks_ties(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(14)
    # The second sequence starts mid-tile. The last empty candidate is padding.
    positions = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 7, 8], [*range(16)]], device=device
    )
    ends = torch.tensor([[3, -1, 10, 14], [3, 7, 11, 15]], device=device)
    q = torch.randn(2, 16, 4, 32, device=device, dtype=torch.bfloat16)
    keys = torch.randn(2, 4, 32, device=device, dtype=torch.bfloat16)
    q[:, 12:] = 0
    actual = select_compressed_blocks(q, keys, ends, positions, 4, 4).cpu()
    dots = (
        torch.einsum("bthd,bgd->bthg", q.cpu().float(), keys.cpu().float())
        .relu()
        .sum(2)
    )
    for b in range(2):
        for t, p in enumerate(positions[b].tolist()):
            visible = [i for i, e in enumerate(ends[b].tolist()) if t - p + 3 <= e <= t]
            chosen = (
                max(visible, key=lambda i: float(dots[b, t, i])) if visible else None
            )
            assert actual[b, t].tolist() == [
                int(ends[b, chosen]) - 3 if chosen is not None else -1,
                t + 1 - (p + 1) % 4,
            ]


@pytest.mark.parametrize(
    "device,dtype",
    [("cpu", torch.float32), ("cuda", torch.bfloat16), ("cuda", torch.float16)],
)
def test_grouped_attention_and_vjp_match_dense_causal_sdpa(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(5)
    batch, tokens, heads, groups, width = 2, 37, 8, 2, 64
    starts = torch.full((batch, tokens, 3), -1, dtype=torch.int32, device=device)
    starts[:, 1:, 0] = 0
    starts[:, 11:, 1] = 7
    starts[:, 18:, 2] = 15
    x = [
        torch.randn(
            batch, tokens, h, width, device=device, dtype=dtype, requires_grad=True
        )
        for h in (heads, groups, groups)
    ]
    out = selected_block_attention(*x, starts, 4)
    grad = torch.randn_like(out)
    actual = (out, *torch.autograd.grad(out, x, grad))
    ref = [v.detach().float().requires_grad_(True) for v in x]
    ids = torch.arange(tokens, device=device)
    visible = (
        (ids >= starts.unsqueeze(-1))
        & (ids < starts.unsqueeze(-1) + 4)
        & (starts.unsqueeze(-1) >= 0)
    ).any(2)
    visible &= ids[:, None] >= ids
    q, k, v = (t.transpose(1, 2) for t in ref)
    expected = F.scaled_dot_product_attention(
        q,
        k.repeat_interleave(heads // groups, 1),
        v.repeat_interleave(heads // groups, 1),
        attn_mask=visible[:, None],
    ).transpose(1, 2)
    reference = (expected, *torch.autograd.grad(expected, ref, grad.float()))
    for computed, wanted in zip(actual, reference, strict=True):
        tol = (
            3e-2
            if dtype == torch.bfloat16
            else 5e-3
            if dtype == torch.float16
            else 2e-6
        )
        torch.testing.assert_close(computed.float(), wanted, atol=tol, rtol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("budget", (4, 12, 68))
def test_device_ranking_matches_earliest_ties_across_padded_tiles(budget):
    torch.manual_seed(35)
    pos = torch.tensor([[*range(19), *range(34)], [*range(53)]], dtype=torch.int32)
    k = torch.randn(2, 53, 32)
    from mlops.qwen4 import compress_keys

    keys, ends, _ = compress_keys(k, pos, 4)
    q = torch.randn(2, 53, 4, 32)
    q[:, ::3] = 0
    reference = select_compressed_blocks(q, keys, ends, pos, 4, budget)
    device = select_compressed_blocks(
        q.cuda(), keys.cuda(), ends.cuda(), pos.cuda(), 4, budget
    )
    torch.testing.assert_close(device.cpu(), reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("pools", "budget"), ((16384, 2048), (32769, 2048), (65536, 2048), (65536, 8192))
)
def test_long_indexer_merges_rank_tiles_with_stable_global_ties(pools, budget):
    torch.manual_seed(370)
    # Interleave eligible ends across every rank tile. Zero queries tie all
    # eligible groups, while the other rows select by score across tiles.
    pos = torch.arange(19, dtype=torch.int32)[None, :]
    ends = (torch.arange(pools, dtype=torch.int32) % 4 * 4 + 3)[None, :]
    keys = torch.randint(-5, 6, (1, pools, 16)).float()
    q = torch.randint(-3, 4, (1, 19, 2, 16)).float()
    q[:, ::3] = 0
    expected = select_compressed_blocks(q, keys, ends, pos, 4, budget)
    actual = select_compressed_blocks(
        q.cuda(), keys.cuda(), ends.cuda(), pos.cuda(), 4, budget
    )
    torch.testing.assert_close(actual.cpu(), expected)
