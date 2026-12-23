"""Compare a real exchange and its adjoint with independent packed attention."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from mlops.context_parallel import (
    ContextGroup,
    context_attention,
    exchange_cost,
    gather_rows,
    heads_to_rows,
    preceding_rows,
    rows_to_heads,
    sum_statistics,
)


def _reference(q, k, v, lengths):
    # Explicit causal softmax per document. No MLOps attention or CP primitives.
    results = []
    repeats = q.shape[1] // k.shape[1]
    offset = 0
    for length in lengths:
        span = slice(offset, offset + length)
        query = q[span].float().transpose(0, 1)
        key, value = [
            t[span].float().transpose(0, 1).repeat_interleave(repeats, dim=0)
            for t in (k, v)
        ]
        score = (query @ key.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
        mask = torch.ones_like(score, dtype=torch.bool).triu(1)
        result = score.masked_fill(mask, -torch.inf).softmax(-1) @ value
        results.append(result.transpose(0, 1))
        offset += length
    return torch.cat(results).to(q.dtype)


def _worker(rank, world, rendezvous, cuda):
    torch.set_num_threads(1)
    if cuda:
        torch.cuda.set_device(rank)
    device = torch.device("cuda", rank) if cuda else torch.device("cpu")
    dist.init_process_group(
        "nccl" if cuda else "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=90),
    )
    try:
        opts = {"size": world, "name": "test"}
        with ContextGroup("test", dist.group.WORLD):
            x = torch.arange(world * 8 * 8 * 4, device=device).view(-1, 8, 4)
            local = x.chunk(world)[rank]
            by_head = rows_to_heads(local, **opts)
            torch.testing.assert_close(by_head, x.chunk(world, dim=1)[rank])
            torch.testing.assert_close(heads_to_rows(by_head, **opts), local)
            shard = local[:3].float().requires_grad_()
            owner = torch.tensor([rank], device=device)
            full = gather_rows(shard, **opts)
            before = preceding_rows(shard, owner, 5, **opts)
            expected = torch.cat([part[:3] for part in x.chunk(world)]).float()
            torch.testing.assert_close(full, expected)
            padded = torch.cat((expected.new_zeros(5, 8, 4), expected))
            torch.testing.assert_close(before, padded[3 * rank : 3 * rank + 5])
            (full.sum() * (rank + 1) + before.sum()).backward()
            idx = rank * 3 + torch.arange(3, device=device)
            uses = sum(
                ((idx < r * 3) & (idx >= r * 3 - 5)).float() for r in range(world)
            )
            expect = uses + world * (world + 1) // 2
            torch.testing.assert_close(
                shard.grad, expect[:, None, None].expand_as(shard)
            )
            # One-hop halo is used by local windows and small convolutions.
            prefix = preceding_rows(shard, owner, 2, **opts)
            torch.testing.assert_close(prefix, padded[3 * rank + 3 : 3 * rank + 5])
            (vjp,) = torch.autograd.grad(prefix.sum() * (rank + 1), shard)
            expected_vjp = torch.zeros_like(shard)
            if rank < world - 1:
                expected_vjp[-2:] = rank + 2
            torch.testing.assert_close(vjp, expected_vjp)
            statistics = torch.tensor([rank, 1], device=device)
            assert sum_statistics(statistics, **opts).tolist() == [
                world * (world - 1) // 2,
                world,
            ]
            assert statistics.tolist() == [rank, 1]
            dtype = torch.bfloat16 if cuda else torch.float32
            tolerance = 0.035 if cuda else 3e-5
            # Same storage, different document boundaries. Include a rank with
            # no local output derivative and dangling empty metadata slots.
            cu = torch.zeros(7, dtype=torch.int32, device=device)
            for kv in (1, 2, 4):
                for lengths in ([1, 63, 65, 127], [256], [239, 3, 14]):
                    torch.manual_seed(123)
                    cu[1:].copy_(
                        torch.tensor(
                            [*lengths, *([0] * (6 - len(lengths)))], device=device
                        ).cumsum(0)
                    )
                    full = [
                        torch.randn(
                            256, h, 64, device=device, dtype=dtype, requires_grad=True
                        )
                        for h in (8, kv, kv)
                    ]
                    inputs = [
                        t.chunk(world)[rank].detach().requires_grad_() for t in full
                    ]
                    expected = _reference(*full, lengths)
                    grad = torch.randn_like(expected)
                    grad.chunk(world)[0].zero_()
                    expected.backward(grad)
                    actual = context_attention(*inputs, cu, 256, **opts)
                    actual.backward(grad.chunk(world)[rank])
                    for a, b in [
                        (actual, expected),
                        *((i.grad, f.grad) for i, f in zip(inputs, full, strict=True)),
                    ]:
                        torch.testing.assert_close(
                            a, b.chunk(world)[rank], atol=tolerance, rtol=tolerance
                        )
            with pytest.raises(ValueError, match="already registered"):
                ContextGroup("test", dist.group.WORLD)
        with pytest.raises(RuntimeError, match="not been bound"):
            rows_to_heads(local, **opts)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_packed_cpu(tmp_path, world):
    mp.spawn(_worker, args=(world, (tmp_path / "group").as_uri(), False), nprocs=world)


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_packed_cuda(tmp_path):
    mp.spawn(_worker, args=(2, (tmp_path / "group").as_uri(), True), nprocs=2)


def test_exchange_layout_and_cost():
    x = torch.empty(2, 8, 4)
    with pytest.raises(ValueError, match="detached"):
        sum_statistics(torch.ones(1, requires_grad=True), size=2, name="cp")
    assert exchange_cost(x).workspace_bytes == 0
    assert exchange_cost(x.transpose(1, 2)).workspace_bytes == x.numel() * 4
    with pytest.raises(ValueError, match="head axis"):
        rows_to_heads(x, size=3, name="cp")


@pytest.mark.parametrize("size", [2, 4, 8])
def test_context_recurrence_uses_physical_document_edges(size):
    from mlops.context_parallel import _recurrent_shard
    from mlops.kernels.kda.state import _ranges

    rows = 129
    total = size * rows
    for docs in (
        [total],
        [0, rows, 0, total - rows],
        [rows - 1, 2, 0, total - rows - 1],
        [1, 0, total - 3, 1, 1],
    ):
        boundaries = torch.tensor([0, *docs, 0]).cumsum(0)
        for rank in range(size):
            local, edges, history = _recurrent_shard(
                boundaries, rows, torch.tensor([rank])
            )
            start = rank * rows
            segments = [
                (a, b)
                for a, b in zip(
                    boundaries[:-1].tolist(), boundaries[1:].tolist(), strict=True
                )
                if max(a, start) < min(b, start + rows)
            ]
            assert edges.tolist() == [
                0,
                min(rows, segments[0][1] - start),
                max(0, segments[-1][0] - start),
                rows,
                segments[0][0] // rows,
                (segments[-1][1] - 1) // rows,
            ]
            assert history.item() == start - segments[0][0]
            assert [n for n in local.diff().tolist() if n] == [
                min(b, start + rows) - max(a, start) for a, b in segments
            ]
            offsets = torch.nn.functional.pad(
                ((local.diff() + 63) // 64).cumsum(0), (1, 0)
            )
            for reverse in (True, False):
                edge = edges[2:4] if reverse else edges[:2]
                initial = object()
                parts = _ranges(local, offsets, (edge, initial), reverse=reverse)
                assert parts[0][2] is initial and parts[1][2] is None
                coverage = []
                for cu, base, _ in parts:
                    coverage.extend(
                        (a, b, int(base[i]))
                        for i, (a, b) in enumerate(
                            zip(cu[:-1].tolist(), cu[1:].tolist(), strict=True)
                        )
                        if a < b
                    )
                assert sorted(coverage) == [
                    (int(local[i]), int(local[i + 1]), int(offsets[i]))
                    for i in range(len(local) - 1)
                    if local[i] < local[i + 1]
                ]
