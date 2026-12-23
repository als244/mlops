"""Selected block GQA against dense masked SDPA and explicit index scoring."""

from unittest.mock import Mock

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
    ("pools", "budget"),
    (
        (8192, 2048),
        (16384, 2048),
        (32768, 2048),
        (32769, 2048),
        (65536, 2048),
        (65536, 8192),
    ),
)
def test_long_indexer_preserves_stable_global_ties(pools, budget):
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_batched_block_ranking_proves_or_refines_its_shortlist():
    from mlops.kernels.compressed_block_ranking import _rank_compressed_blocks

    pools, keep, samples = 16385, 512, 1024
    probe = (torch.arange(samples) * pools + pools // 2) // samples
    probe_rank = (3 * keep * samples + pools) // (2 * pools)
    scores = torch.zeros(7, pools)
    scores[0] = torch.rand(pools, generator=torch.Generator().manual_seed(27))
    scores[1, probe] = 1
    # Too few entries above the sampled threshold, then too many to store.
    scores[1, probe[:probe_rank]] = 2
    scores[2] = 1
    scores[2, probe] = 0
    scores[3, ::3] = 1
    scores[4, 200:] = -torch.inf
    scores[5] = -torch.inf
    scores[6, 7::13] = torch.inf
    ends = torch.arange(3, 4 * pools, 4, dtype=torch.int64)
    positions = torch.tensor([17, 13, 4, 2, 0, 29, 7], dtype=torch.int64)
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :keep]
    expected = (ends[order] - 3).masked_fill(~scores.gather(1, order).isfinite(), -1)
    tail = 197 + torch.arange(len(scores)) + 1 - (positions + 1) % 4
    actual = torch.empty((len(scores), keep + 1), device="cuda", dtype=torch.int32)
    scratch = torch.empty((len(scores), 2 * keep), device="cuda", dtype=torch.int32)
    _rank_compressed_blocks[(len(scores),)](
        scores.cuda(),
        ends.cuda(),
        positions.cuda(),
        actual,
        scratch,
        197,
        pools,
        4,
        keep,
        4096,
        samples,
        probe_rank,
        2 * keep,
        keep,
        num_warps=8,
    )
    torch.testing.assert_close(
        actual.cpu(), torch.cat((expected, tail[:, None]), 1).int()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("pools", "keep"),
    [
        (1, 1),
        (33, 17),
        (4099, 1),
        (4099, 173),
        (8193, 1001),
        (8193, 2049),
        (9991, 6003),
        (4096, 4096),
    ],
)
def test_selection_orders_every_requested_rank(pools, keep, monkeypatch):
    from mlops.kernels import selected_attention

    # Distinct physical ends expose incorrect ordering, even at a boundary
    # between output rank tiles. Inject scores to cover the complete row.
    generator = torch.Generator().manual_seed(503)
    scores = torch.randint(0, 11, (7, pools), generator=generator).float()
    scores[0] = 0
    scores[1, 2::3] = -torch.inf
    scores[2] = -torch.inf
    scores[3, ::3] = torch.inf
    scores[4] = torch.arange(pools)
    scores[5] = scores[4].flip(0)
    gpu_scores = scores.cuda()

    def inject_scores(q, pooled, ends, positions, first, block_size, *, out):
        return out.copy_(gpu_scores[first : first + len(out)])

    monkeypatch.setattr(selected_attention, "block_scores", inject_scores)
    ends = torch.randperm(pools, generator=generator).int()
    positions = torch.tensor([[0, 1, 2, 3, 0, 1, 2]], device="cuda")
    q = torch.zeros((1, 7, 1, 16), device="cuda")
    pooled = torch.zeros((1, pools, 16), device="cuda")
    result = select_compressed_blocks(q, pooled, ends[None].cuda(), positions, 1, keep)
    order = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :keep]
    expected = ends[order].masked_fill(~scores.gather(1, order).isfinite(), -1)
    torch.testing.assert_close(result[0, :, :-1].cpu(), expected)
    torch.testing.assert_close(
        result[0, :, -1].cpu(), torch.arange(1, 8, dtype=torch.int32)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("slots", [4, 513])
@pytest.mark.parametrize("origin", [0, 73])
def test_grouped_kv_backward_preserves_block_multiplicity_and_packing(slots, origin):
    from mlops.kernels.selected_attention import apply
    from mlops.kernels.selected_attention_backward import grouped_backward

    torch.manual_seed(418)
    batch, tokens, heads, groups, width, block = 2, 73, 16, 2, 256, 4
    q, k, v = (
        torch.randn(batch, rows, h, width, device="cuda", dtype=torch.bfloat16)
        for rows, h in (
            (tokens, heads),
            (tokens + origin, groups),
            (tokens + origin, groups),
        )
    )
    row = torch.arange(origin, tokens + origin, device="cuda").expand(batch, -1)
    split = origin + torch.tensor([[27], [34]], device="cuda")
    begin = torch.where(row < split, 0, split)
    starts = torch.stack((begin, row - (row - begin) % block, begin, row + 1), -1).int()
    if slots == 513:
        # Exercise a real pair, a repeated half, a causal tail, and unaligned
        # document starts. Slot 512 must also fit the packed member record.
        starts = F.pad(starts, (0, slots - 4), value=-1)
        starts[..., 512] = begin + 4
        starts[..., 511] = begin
    starts[:, ::11] = -1
    grad = torch.randn_like(q)
    actual, lse = apply(q, k, v, starts, block, origin=origin)
    derivatives = grouped_backward(
        q, k, v, starts, actual, lse, grad, block, origin=origin
    )

    # Repeated or overlapping blocks put a key into the softmax more than once.
    # Log multiplicity reproduces that distribution using independent dense SDPA.
    keys = torch.arange(tokens + origin, device="cuda")
    copies = (
        (starts[..., None] >= 0)
        & (starts[..., None] <= keys)
        & (keys < starts[..., None] + block)
    ).sum(2)
    bias = copies.float().log().masked_fill(keys > row[..., None], -torch.inf)
    ref = [x.detach().float().requires_grad_() for x in (q, k, v)]
    rq, rk, rv = (x.transpose(1, 2) for x in ref)
    expected = F.scaled_dot_product_attention(
        rq,
        rk.repeat_interleave(heads // groups, 1),
        rv.repeat_interleave(heads // groups, 1),
        attn_mask=bias[:, None],
    ).transpose(1, 2)
    grads = torch.autograd.grad(expected, ref, grad.float())
    for got, want in zip((actual, *derivatives), (expected, *grads), strict=True):
        assert torch.isfinite(got).all()
        relative = (got.float() - want).norm() / want.norm()
        assert relative < 0.008
        torch.testing.assert_close(got.float(), want, atol=0.08, rtol=0.04)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_first_pair_kernel_load_on_a_fresh_worker():
    from concurrent.futures import ThreadPoolExecutor

    from mlops.kernels.selected_block_pairs import pair_kernel

    if not hasattr(torch.cuda, "_compile_kernel"):
        pytest.skip("runtime CUDA compilation unavailable")
    device = torch.device("cuda", 0)
    torch.cuda.init()
    # Bypass the module cache, as on the first call from autograd.
    with ThreadPoolExecutor(max_workers=1) as worker:
        kernel = worker.submit(pair_kernel.__wrapped__, device).result()
    assert kernel is not None


@pytest.mark.parametrize(
    "rows,keys,ordered,wide",
    [
        (65536, 65536, False, False),
        (131072, 131072, True, False),
        (16384, 131072, False, False),
        (32768, 262144, True, False),
        (131072, 1048576, True, True),
    ],
)
def test_selected_attention_workspace_in_captured_graph(rows, keys, ordered, wide):
    from torch.fx.experimental.proxy_tensor import make_fx

    context = "cp" if rows != keys else ""

    def run(q, k, v, iq, pooled, ends, positions):
        starts = select_compressed_blocks(
            iq, pooled, ends, positions, 4, 2048, physical_blocks=True, context=context
        )
        out, _ = torch.ops.mlops.selected_block_gqa_fwd(q, k, v, starts, 4, context)
        return torch.autograd.grad(out, (q, k, v), torch.empty_like(q))

    def tensor(*shape, grad=False, dtype=torch.bfloat16):
        return torch.empty(1, *shape, device="meta", dtype=dtype, requires_grad=grad)

    graph = make_fx(run)(
        tensor(rows, 16, 256, grad=True),
        tensor(keys, 2, 256, grad=True),
        tensor(keys, 2, 256, grad=True),
        tensor(rows, 4, 128),
        tensor(keys // 4, 128),
        tensor(keys // 4, dtype=torch.int64),
        tensor(rows, dtype=torch.int64),
    )
    calls = {node.target: node.args for node in graph.graph.nodes}
    selector = calls[torch.ops.mlops.select_compressed_blocks.default]
    backward = calls[torch.ops.mlops.selected_block_gqa_grouped_bwd.default]
    # Dispatcher omits trailing defaults in archived and short-context graphs.
    assert (selector[8] if len(selector) > 8 else False) is wide
    assert (backward[10] if len(backward) > 10 else False) is ordered


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_long_grouped_backward_uses_saved_selection_across_query_windows():
    from torch.fx.experimental.proxy_tensor import make_fx

    from mlops.operator_metadata.chunking import COMPLETE_SEQUENCE_TARGETS

    torch.manual_seed(4097)
    tokens = 4097
    q, k, v = [
        torch.randn(
            1, tokens, h, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        for h in (16, 2, 2)
    ]
    row = torch.arange(tokens, device="cuda", dtype=torch.int32)
    starts = torch.full((1, tokens, 513), -1, dtype=torch.int32, device="cuda")
    starts[0, :, :3] = torch.stack((row % 13, row - row % 4, row % 13), -1)
    starts[0, :, -2] = 4
    starts[0, :, -1] = 0
    grad = torch.randn_like(q)

    def vjp(q, k, v, starts, grad):
        out = selected_block_attention(q, k, v, starts, 4)
        return torch.autograd.grad(out, (q, k, v), grad)

    graph = make_fx(vjp, tracing_mode="fake")(q, k, v, starts, grad)
    calls = [node.target for node in graph.graph.nodes if node.op == "call_function"]
    grouped = torch.ops.mlops.selected_block_gqa_grouped_bwd.default
    assert grouped in calls
    assert str(grouped) in COMPLETE_SEQUENCE_TARGETS
    assert torch.ops.mlops.selected_block_gqa_bwd.default not in calls
    assert next(n for n in graph.graph.nodes if n.target == grouped).args[-1] is True
    actual = graph(q, k, v, starts, grad)
    out, lse = torch.ops.mlops.selected_block_gqa_fwd(q, k, v, starts, 4)
    reference = torch.ops.mlops.selected_block_gqa_bwd(
        grad, q, k, v, starts, out, lse, 4
    )
    archived = grouped(grad, q, k, v, starts, out, lse, 4)
    for result in (actual, archived):
        for got, want in zip(result, reference, strict=True):
            assert (got.float() - want.float()).norm() / want.float().norm() < 0.001


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_query_pairs_preserve_all_slots_including_collisions_and_duplicates():
    from mlops.kernels.selected_query_pairs import PAIR_PITCH, query_pair_kernel

    device = torch.device("cuda", torch.cuda.current_device())
    kernel = query_pair_kernel(device)
    if kernel is None:
        pytest.skip("runtime CUDA compilation unavailable")
    starts = torch.full((2, 7, 513), -1, device=device, dtype=torch.int32)
    # 0 and 4,181 hash to the same bucket. A collision can lose an
    # optimization but cannot cause an unrelated slot to change sides.
    starts[0, 1, :5] = torch.tensor([0, 4181, 7, 7, 4], device=device)
    starts[0, 2, :5] = torch.tensor([4181, 0, 8, 7, 7], device=device)
    starts[0, 1:3, 512] = 9
    starts[1, 3:5] = torch.arange(513, device=device)
    starts[1, 5] = torch.arange(513, device=device)
    starts[1, 6] = starts[1, 5] + 1000
    records = torch.full((2, 4, 2, PAIR_PITCH), -7, device=device, dtype=torch.int32)
    kernel(
        grid=(3, 2, 1),
        block=(256, 1, 1),
        args=[starts, records, 1, 7, records.stride(0), PAIR_PITCH],
    )
    records, starts = records.cpu(), starts.cpu()
    assert (records[:, 3] == -7).all()
    assert records[1, 1, 0, 1026] < 1026
    assert records[1, 2, 0, 1026] == 1026
    for b in range(2):
        for pair in range(3):
            keys, slots = records[b, pair]
            length = int(keys[1026])
            assert 513 <= length <= 1026
            for side in range(2):
                index = (slots[:length] >> (10 * side)) & 1023
                live = index != 1023
                ids, order = index[live].sort()
                torch.testing.assert_close(ids, torch.arange(513, dtype=ids.dtype))
                torch.testing.assert_close(
                    keys[:length][live][order], starts[b, 1 + 2 * pair + side]
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("tokens", "grad_offset"),
    [(4097, 0), (4097, 1), (8193, 0), (8193, 1), (12289, 0), (12289, 1)],
    ids=[
        "aligned",
        "unaligned",
        "packed",
        "unaligned-long",
        "ordered",
        "ordered-unaligned",
    ],
)
def test_paired_backward_against_explicit_pytorch_attention(
    monkeypatch, tokens, grad_offset
):
    from mlops.kernels import selected_attention_backward as backward
    from mlops.kernels import selected_kv_hopper
    from mlops.kernels.selected_query_pairs import query_pair_kernel

    device = torch.device("cuda", torch.cuda.current_device())
    if query_pair_kernel(device) is None:
        pytest.skip("runtime CUDA compilation unavailable")
    # Force the Hopper specialization only where bulk reductions are legal.
    capability = torch.cuda.get_device_capability()
    ordered = tokens == 12289
    window = 4096 if ordered and capability >= (9, 0) else 2048
    if capability >= (9, 0):
        monkeypatch.setattr(backward, "_HOPPER", capability)
        pack = Mock(wraps=selected_kv_hopper.pack_kernel(device, window=window))
        monkeypatch.setattr(selected_kv_hopper, "pack_kernel", lambda _, **kw: pack)
    torch.manual_seed(532)
    # At 8193 tokens, two windows pack into the dQ tail, two overlap
    # it, and one is partial. Batch 1 checks the noncompact scratch stride.
    batch = 2
    q, k, v = [
        torch.randn(batch, tokens, h, 256, device=device, dtype=torch.bfloat16)
        for h in (16, 2, 2)
    ]
    row = torch.arange(tokens, device=device).expand(batch, -1)
    # Bound the number of queries accumulating into a document's first keys.
    begin = row - row % 1037 if tokens > 4097 else torch.where(row < 1037, 0, 1037)
    tail = row - (row - begin) % 4
    selected = torch.stack((tail, begin, begin + 4, begin, row + 1, tail - 4), -1)
    selected = selected.masked_fill(selected < begin[..., None], -1)
    selected[1, 1::2] = selected[1, 1::2].flip(-1)
    selected[:, ::37] = -1
    starts = torch.full((batch, tokens, 513), -1, device=device, dtype=torch.int32)
    starts[:, :, [0, 1, 27, 401, 511, 512]] = selected.int()
    # The vectorized KV loads require a 16-byte base. Even a contiguous
    # tensor can have a storage offset that makes those loads invalid.
    storage = torch.randn(q.numel() + grad_offset, device=device, dtype=q.dtype)
    grad = storage[grad_offset:].view_as(q)
    out, lse = torch.ops.mlops.selected_block_gqa_fwd(q, k, v, starts, 4)
    # The job map must keep the measured allocation even on an aligned
    # input where Hopper consumes fewer records in the map.
    allocations = []
    empty = torch.empty

    def record_empty(*args, **kwargs):
        result = empty(*args, **kwargs)
        if result.dtype == torch.int32:
            allocations.append(result.numel())
        return result

    original = starts.clone()
    with monkeypatch.context() as scoped:
        scoped.setattr(torch, "empty", record_empty)
        actual = backward.grouped_backward(
            q, k, v, starts, out, lse, grad, 4, key_ordered=ordered
        )
    assert torch.equal(starts, original)
    job_capacity = (tokens + 3) // 4 + window * 513 // 64
    assert batch * job_capacity in allocations

    if capability >= (9, 0):
        calls = [call.kwargs["args"] for call in pack.call_args_list]
        expected_windows = (
            list(range(0, tokens - 3 * window + 1, window)) if not grad_offset else []
        )
        assert [first for _, _, _, first, _ in calls] == expected_windows
        for _, _, scratch, _, _ in calls:
            assert scratch.data_ptr() == actual[0][:, -2 * window :].data_ptr()
            assert scratch.stride(0) == actual[0].stride(0)

    # Explicitly gather all four keys of every selected slot, including
    # repeats. The two members can straddle a document boundary.
    x, a, b = [t.float().requires_grad_() for t in (q, k, v)]
    keys = (selected[..., None] + torch.arange(4, device=device)).flatten(2)
    valid = (selected >= 0).repeat_interleave(4, dim=2) & (keys <= row[..., None])
    index = (
        torch.arange(batch, device=device)[:, None, None],
        keys.masked_fill(~valid, 0),
    )
    scores = torch.einsum("btghd,btkgd->btghk", x.unflatten(2, (2, 8)), a[index]) / 16
    mask = valid[:, :, None, None, :]
    scores = scores.masked_fill(~mask, -torch.inf)
    scores = torch.where(mask.any(-1, keepdim=True), scores, 0)
    p = scores.softmax(-1).masked_fill(~mask, 0)
    expected = torch.einsum("btghk,btkgd->btghd", p, b[index]).flatten(2, 3)
    grads = torch.autograd.grad(expected, (x, a, b), grad.float())
    for got, want in zip((out, *actual), (expected, *grads), strict=True):
        assert (got.float() - want).norm() / want.norm() < 0.008
    for got, want in ((out, expected), (actual[0], grads[0])):
        torch.testing.assert_close(got.float(), want, atol=0.08, rtol=0.04)

    # Thousands of query contributions can cancel in a single dK or dV.
    # For the elementwise check, reproduce the two BF16 GEMM operands in
    # PyTorch and sum by key. The norm checks above still use FP32 autograd.
    with torch.no_grad():
        dy = grad.float().unflatten(2, (2, 8))
        prob = torch.exp(scores - lse.view(batch, tokens, 2, 8, 1)).masked_fill(
            ~mask, 0
        )
        dp = torch.einsum("btghd,btkgd->btghk", dy, b[index])
        delta = (out.float() * grad.float()).sum(-1).view(batch, tokens, 2, 8, 1)
        ds = prob * (dp - delta) / 16
        for got, weights, src in (
            (actual[1], ds, x.unflatten(2, (2, 8))),
            (actual[2], prob, dy),
        ):
            terms = torch.einsum("btghk,btghd->btkgd", weights.to(q.dtype).float(), src)
            want = torch.zeros_like(a).index_put_(index, terms, accumulate=True)
            torch.testing.assert_close(got.float(), want, atol=0.08, rtol=0.04)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_adjacent_blocks_pair_once_and_keep_unaligned_starts_and_duplicates():
    from mlops.kernels.selected_block_pairs import pair_kernel

    device = torch.device("cuda", torch.cuda.current_device())
    kernel = pair_kernel(device)
    if kernel is None:
        pytest.skip("runtime CUDA compilation unavailable")
    starts = torch.full((2, 21, 513), -1, device=device, dtype=torch.int32)
    starts[0, 19, :6] = torch.tensor([0, 4, 0, 4, 3, 20], device=device)
    starts[0, 19, 512] = 0
    starts[1, 20, :3] = torch.tensor([12, 8, 15], device=device)
    counts = torch.zeros((2, 6), device=device, dtype=torch.int32)
    # A short last window still uses the full window stride between batches.
    pairs = torch.full((2, 5, 513), -2, device=device, dtype=torch.int32)
    kernel(
        grid=(2, 2, 1),
        block=(256, 1, 1),
        args=[starts, counts, pairs, 19, 21, 6, 5, 0],
    )
    assert counts.tolist() == [[4, 1, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0]]
    assert pairs[0, 0, :6].tolist() == [513, 513, 513, -1, 516, -1]
    assert pairs[0, 0, 512].item() == 3
    assert pairs[1, 1, :3].tolist() == [-1, 0, 516]
    assert (pairs[:, 2:] == -2).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_colliding_candidates_cannot_pair_unrelated_keys():
    from mlops.kernels.selected_block_pairs import pair_kernel

    device = torch.device("cuda", torch.cuda.current_device())
    kernel = pair_kernel(device)
    if kernel is None:
        pytest.skip("runtime CUDA compilation unavailable")
    # Eight-key groups 2 and 2586 both hash to bucket 966. The two
    # highest slot indices belong to different groups.
    tokens = 20693
    starts = torch.empty((1, tokens, 513), device=device, dtype=torch.int32)
    starts[0, -1].fill_(-1)
    starts[0, -1, :4] = torch.tensor([16, 20692, 20, 20688], device=device)
    bins = (tokens + 3) // 4
    counts = torch.zeros((1, bins), device=device, dtype=torch.int32)
    pairs = torch.empty_like(starts[:, :1])
    kernel(
        grid=(1, 1, 1),
        block=(256, 1, 1),
        args=[starts, counts, pairs, tokens - 1, tokens, bins, 1, 0],
    )
    assert counts.sum().item() == 4
    assert pairs[0, 0, :4].tolist() == [513] * 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_physical_ranking_packed_boundaries_dense_ties_and_nondefault_stream():
    from mlops.kernels.physical_block_ranking import rank_kernel

    if rank_kernel(torch.device("cuda", torch.cuda.current_device())) is None:
        pytest.skip("CUB headers and NVRTC required")
    torch.manual_seed(71)
    # A document boundary in the middle of a pool and enough valid
    # tied columns to exceed the on-chip shortlist.
    tokens = 8192
    with torch.cuda.stream(torch.cuda.Stream()):
        pos = torch.arange(tokens, device="cuda").repeat(2, 1)
        pos[1, 1103:] -= 1103
        physical = torch.arange(tokens, device="cuda").expand_as(pos)
        ends = torch.where(pos % 4 == 3, physical, -1).view(2, -1, 4).amax(-1)
        q = torch.randn(2, tokens, 4, 128, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(2, tokens // 4, 128, dtype=q.dtype, device="cuda")
        q[:, -17:] = 0
        k[0, 501:1900] = k[0, 0].clone()
        fast = select_compressed_blocks(q, k, ends, pos, 4, 2048, physical_blocks=True)
        generic = select_compressed_blocks(q, k, ends, pos, 4, 2048)
        torch.testing.assert_close(fast, generic, atol=0, rtol=0)
        assert fast[1, 1103, :-1].eq(-1).all()
        assert fast[1, 1103, -1] == 1103
        torch.testing.assert_close(
            fast[0, -1, :-1], torch.arange(0, 2048, 4, device="cuda", dtype=torch.int32)
        )


def test_physical_block_promise_is_optional_for_arbitrary_ends():
    q = torch.ones(1, 8, 4, 128)
    k = torch.ones(1, 2, 128)
    pos = torch.arange(8)[None]
    ends = torch.tensor([[7, 3]])
    # Earlier *column* breaks a tie even for non-monotonic physical ends.
    assert select_compressed_blocks(q, k, ends, pos, 4, 4)[0, -1, 0] == 4
    ends = ends.flip(-1)
    expected = select_compressed_blocks(q, k, ends, pos, 4, 4)
    actual = select_compressed_blocks(q, k, ends, pos, 4, 4, physical_blocks=True)
    assert torch.equal(actual, expected)
