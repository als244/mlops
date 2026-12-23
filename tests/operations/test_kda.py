import gc
import weakref

import pytest
import torch

from mlops import explicit, kimi_delta_attention


def recurrence(q, k, v, g, beta, lengths):
    output = []
    start = 0
    for length in lengths:
        state = torch.zeros(
            q.shape[1], q.shape[2], v.shape[2], device=q.device, dtype=torch.float32
        )
        for t in range(start, start + length):
            state = state * g[t].float().exp().unsqueeze(-1)
            correction = (
                v[t].float() - (state * k[t].float().unsqueeze(-1)).sum(-2)
            ) * beta[t].float().unsqueeze(-1)
            state = state + k[t].float().unsqueeze(-1) * correction.unsqueeze(-2)
            output.append(
                (state * (q[t].float() * q.shape[-1] ** -0.5).unsqueeze(-1)).sum(-2)
            )
        start += length
    return torch.stack(output).to(v.dtype)


@pytest.mark.parametrize("lengths", [(79,), (31, 67)])
@pytest.mark.parametrize("compiled", [False, True])
def test_kda_values_gradients(lengths, compiled):
    torch.manual_seed(41)
    shape = (sum(lengths), 2, 64)
    values = [
        torch.nn.functional.normalize(
            torch.randn(shape, device="cuda"), dim=-1
        ).bfloat16()
        for _ in range(2)
    ]
    values += [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16),
        -torch.rand(shape, device="cuda") * 0.3 - 0.01,
        torch.rand(shape[:2], device="cuda", dtype=torch.bfloat16),
    ]
    # Exercise caller-owned strided inputs in the explicit VJP too.
    if len(lengths) > 1:
        values = [torch.stack((x, x), dim=-1)[..., 0] for x in values]
        assert all(not x.is_contiguous() for x in values)
    source = [x.requires_grad_() for x in values]
    reference = [x.detach().clone().requires_grad_() for x in values]
    ends = [0]
    for n in lengths:
        ends.append(ends[-1] + n)
    cumulative = torch.tensor(ends, device="cuda", dtype=torch.int32)
    chunks = torch.tensor(
        [(i, j) for i, n in enumerate(lengths) for j in range((n + 63) // 64)],
        device="cuda",
        dtype=torch.int32,
    )
    fn = (
        torch.compile(kimi_delta_attention, fullgraph=True)
        if compiled
        else kimi_delta_attention
    )
    got = fn(*source, cumulative, chunks)
    expected = recurrence(*reference, lengths)
    dy = torch.randn_like(got)
    actual_grad = torch.autograd.grad(got, source, dy)
    reference_grad = torch.autograd.grad(expected, reference, dy)
    if not compiled:
        output, gates, aqk, akk = explicit.kimi_delta_attention.forward(
            *source, cumulative, chunks
        )
        vjp = explicit.kimi_delta_attention.backward(
            dy, *source, gates, aqk, akk, cumulative, chunks
        )
        torch.testing.assert_close(output, got, rtol=0, atol=0)
        for actual, reference_vjp in zip(vjp, actual_grad):
            torch.testing.assert_close(actual, reference_vjp, rtol=0, atol=0)
        assert not any(t.requires_grad for t in (output, gates, aqk, akk, *vjp))
    errors = []
    for actual, target in zip((got, *actual_grad), (expected, *reference_grad)):
        error = (
            actual.float() - target.float()
        ).norm() / target.float().norm().clamp_min(1e-8)
        errors.append(float(error.detach()))
        assert error < 0.02, errors
    print("KDA output/dQ/dK/dV/dGate/dBeta relative L2:", errors, flush=True)


pytestmark = pytest.mark.gpu


def test_kda_does_not_retain_sequence_metadata():
    def invoke():
        shape = (5, 2, 64)
        q, k, v = (
            torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.1
            for _ in range(3)
        )
        gates = -torch.ones(shape, device="cuda") * 0.2
        beta = torch.ones(shape[:2], device="cuda", dtype=torch.bfloat16) * 0.5
        cumulative = torch.tensor([0, 5], device="cuda", dtype=torch.int64)
        chunks = torch.tensor([[0, 0]], device="cuda", dtype=torch.int64)
        references = weakref.ref(cumulative), weakref.ref(chunks)
        with torch.no_grad():
            output = kimi_delta_attention(q, k, v, gates, beta, cumulative, chunks)
            assert torch.isfinite(output).all()
        return references

    references = invoke()
    gc.collect()
    assert all(reference() is None for reference in references)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("entries", [1, 9, 1024, 1025])
def test_kda_offsets_read_current_metadata(dtype, entries):
    from mlops.kernels.kda.state import _offsets

    # Reuse one strided input with different contents. Identity-based caching
    # would return stale offsets on the second invocation.
    storage = torch.empty(2 * entries, device="cuda", dtype=dtype)
    cumulative = storage[::2]
    for shift in (0, 3):
        lengths = [(0, 1, 63, 64, 65, 129)[(i + shift) % 6] for i in range(entries - 1)]
        ends, expected = [11], [0]
        for length in lengths:
            ends.append(ends[-1] + length)
            expected.append(expected[-1] + (length + 63) // 64)
        cumulative.copy_(torch.tensor(ends, device="cuda", dtype=dtype))
        actual = _offsets(cumulative)
        torch.testing.assert_close(
            actual,
            torch.tensor(expected, device="cuda", dtype=torch.int64),
            rtol=0,
            atol=0,
        )


def test_wy_inputs_only_copy_misaligned_views():
    from mlops.kernels.kda.execution import _wy_input

    data = torch.arange(512).bfloat16()
    start = (-data.data_ptr() % 128) // data.element_size()
    aligned = data.narrow(0, start, 260).view(130, 2)
    assert _wy_input(aligned) is aligned
    odd_shard = aligned[65:]
    assert odd_shard.is_contiguous() and odd_shard.data_ptr() % 128
    prepared = _wy_input(odd_shard)
    torch.testing.assert_close(prepared, odd_shard)


def _check_context_state(rank, size):
    """Compare continuation gradients with the token-by-token FP32 recurrence."""
    import torch.distributed as dist

    from mlops import prepare_packed_sequence_metadata
    from mlops.context_parallel import _recurrent_shard, context_kda

    rows = 65
    tokens = size * rows
    # Slow decay makes missing state or a missing reverse contribution visible.
    stream = torch.Generator(device="cuda").manual_seed(417)
    shape = (tokens, 2, 128)

    def random():
        return torch.randn(shape, device="cuda", generator=stream)

    full = [
        torch.nn.functional.normalize(random(), dim=-1).bfloat16(),
        torch.nn.functional.normalize(random(), dim=-1).bfloat16(),
        random().bfloat16(),
        (-0.001 - random().abs() * 0.002),
        torch.rand(shape[:2], device="cuda", generator=stream).bfloat16(),
    ]
    ref = [x.requires_grad_() for x in full]
    local = [x.chunk(size)[rank].detach().requires_grad_() for x in full]
    dy = random().bfloat16()
    # The first document's only supervision may be on a remote rank.
    dy[:rows].zero_()
    owner = torch.tensor([rank], device="cuda")
    boundaries = torch.empty(6, dtype=torch.int32, device="cuda")
    for lengths in (
        (tokens,),
        (rows, 0, tokens - rows),
        (rows - 1, 2, tokens - rows - 1),
        (3, 0, tokens - 4, 1),
    ):
        boundaries.copy_(
            torch.tensor(
                [0, *lengths, *([0] * (5 - len(lengths)))], device="cuda"
            ).cumsum(0)
        )
        bounds, edges, _ = _recurrent_shard(boundaries, rows, owner)
        cu, chunks = prepare_packed_sequence_metadata(bounds.diff(), local[0][:, 0, 0])
        out = context_kda(*local, cu, chunks, edges, size=size, name="kda")
        got = torch.autograd.grad(out, local, dy.chunk(size)[rank])
        truth = recurrence(*ref, lengths)
        expected = torch.autograd.grad(truth, ref, dy)
        metrics = []
        for a, b in zip((out, *got), (truth, *expected), strict=True):
            target = b.chunk(size)[rank].float()
            metrics.append(
                torch.stack(
                    ((a.float() - target).square().sum(), target.square().sum())
                )
            )
        sums = torch.stack(metrics).detach()
        dist.all_reduce(sums)
        errors = (sums[:, 0] / sums[:, 1].clamp_min(1e-16)).sqrt()
        if rank == 0:
            print(
                "KDA CP output/dQ/dK/dV/dGate/dBeta",
                size,
                lengths,
                errors.tolist(),
                flush=True,
            )
        assert errors.max().item() < 0.02, (lengths, errors)


def _state_worker(rank, rendezvous):
    from datetime import timedelta

    import torch.distributed as dist

    from mlops.context_parallel import ContextGroup

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=240),
    )
    # On a worker error let spawn propagate it and stop the peer. Waiting
    # for communicator teardown can hide an exception behind a pending sum.
    with ContextGroup("kda", dist.group.WORLD):
        _check_context_state(rank, 2)
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_context_kda_matches_recurrence(tmp_path):
    torch.multiprocessing.spawn(
        _state_worker, args=((tmp_path / "context").as_uri(),), nprocs=2
    )
