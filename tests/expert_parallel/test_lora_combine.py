"""Check the shared-outer combine against exact dyadic sums, without NVLink."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.gpu
@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize(
    "width,rank,top_k,reuse", [(2048, 32, 8, True), (384, 48, 5, False)]
)
def test_reduce_before_rounding_and_shared_projection(
    width, rank, top_k, reuse, backward
):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from mlops.expert_parallel.quack.lora.combine import SharedProjection

    # Model two adjacent VMM shards with a padding gap that is absent from
    # the logical slot IDs. Use both a partial token tile and rank-vector tile.
    n = 35
    rows = n * top_k
    pitch = rows + 13
    gen = torch.Generator().manual_seed(93)

    def values(*shape):
        return torch.randint(-20, 21, shape, generator=gen).bfloat16()

    base = values(2, rows, width)
    low = values(2, rows, rank)
    b = torch.zeros(width, rank, dtype=torch.bfloat16)
    b[:, 0] = 1
    p = torch.randint(1, 128, (n, top_k), generator=gen).float() / 512
    slot = torch.arange(rows).reshape(n, top_k)
    owner = slot % 2
    dst = slot + owner * rows
    # Only the first route for each owner has a nonnegative destination.
    dst[:, 2:] = -dst[:, 2:] - 1
    if backward:
        # Include sums that lose precision if rank-local partials use BF16.
        base[:, :, ::2] *= 128
        base[:, ::3, ::2] /= 128
        p.fill_(1)
    scores = torch.cat([torch.zeros_like(p), p]).cuda()

    def reference(x):
        # Integer products and sums are representable exactly in FP32.
        return (x[owner, slot].float() * p[..., None]).sum(1).bfloat16()

    expected = torch.addmm(
        reference(base).float(), reference(low).float(), b.float().T, alpha=0.5
    )
    premature = (base[owner, slot].float() * p[..., None]).bfloat16()
    if backward:
        partial = sum(
            t.float().sum(1).bfloat16() for t in (premature[:, ::2], premature[:, 1::2])
        )
        assert not torch.equal(partial, reference(base))
    else:
        assert not torch.equal(premature.float().sum(1).bfloat16(), reference(base))

    buf = torch.full(
        (2, pitch, width), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    buf[:, :rows].copy_(base)
    local = buf[0, :rows]
    meta = torch.full((2, rows + 31), -1, dtype=torch.int32, device="cuda")
    dp = torch.randn(2, rows, generator=gen)
    meta[1, 7 : 7 + rows].copy_(dp[1].view(torch.int32))
    ctx = {
        "K": top_k,
        "meta_buf": meta,
        "meta_chunk_padded": meta.shape[1],
        "WEIGHTS_OFF": 7,
        "weights_buf_local": meta[0, 7 : 7 + rows],
        "hidden_buf": buf,
        "hidden_buf_local": local,
        "NvS": rows,
        "NvS_padded": pitch,
        "H": width,
        "S": n,
    }
    chunk = SimpleNamespace(
        buffer=SimpleNamespace(_require_ctx=lambda: ctx),
        index=1,
        plan=SimpleNamespace(dst=dst.int().cuda().flatten()),
    )
    stream = torch.cuda.current_stream()
    streams = SimpleNamespace(
        comm=stream,
        transfer=stream,
        range=lambda *a, **kw: nullcontext(),
        bulk=lambda *a: nullcontext(),
        record=lambda _: None,
    )
    barriers = []

    def sync(context):
        assert context is ctx
        barriers.append(True)
        if len(barriers) == 3:
            # The peer also stages its compact rows after the base gather.
            buf[1].view(-1)[: rows * rank].copy_(low[1].flatten())

    outer = b.T.contiguous().cuda().T if backward else b.cuda()
    down = SharedProjection(
        local if reuse else base[0].cuda(), low[0].cuda(), outer, 0.5
    )
    if not reuse:
        local.fill_(float("nan"))
    kwargs = {"dp": dp[0].cuda()} if backward else {"probabilities": scores}
    (combined, score_grad), released = down.combine(streams, chunk, sync, **kwargs)
    if backward:
        torch.testing.assert_close(score_grad.cpu(), dp[owner, slot], rtol=0, atol=0)
    else:
        assert score_grad is None
    released.synchronize()
    result, reduced = SharedProjection.project([combined])
    torch.testing.assert_close(reduced.cpu(), reference(low), rtol=0, atol=0)
    assert len(barriers) == 4
    assert torch.isnan(buf[:, rows:]).all()
    torch.testing.assert_close(result.cpu(), expected.bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "layout,precision,rank,expected",
    [
        ("shared_outer", "bf16", 64, True),
        ("shared_outer", "bf16", 80, False),
        ("shared_outer", "fp8_current", 32, False),
        ("per_expert", "bf16", 32, False),
    ],
)
def test_shared_down_state_is_one_vector_per_token_across_chunks(
    layout, precision, rank, expected
):
    from mlops.expert_parallel import LoRAConfig, QuackMoEConfig
    from mlops.expert_parallel.lora import signature
    from mlops.expert_parallel.quack.config import config_signature
    from mlops.expert_parallel.quack.lora.operators import _fake_state
    from mlops.expert_parallel.quack.operators import _fake_state as base_state

    config = QuackMoEConfig(
        ep_size=2,
        num_experts=8,
        top_k=2,
        model_dim=128,
        expert_hidden_dim=128,
        tokens_per_rank=512,
        num_chunks=2,
        compute_precision=precision,
    )
    adapter = LoRAConfig(rank=rank, alpha=rank, routed_experts=layout)
    x = torch.empty((512, 128), device="meta", dtype=torch.bfloat16)
    spec = signature(config_signature(config), adapter)
    state = _fake_state(x, spec, [])
    extra = state[len(base_state(x, config)) :]
    assert [(t.shape, t.dtype) for t in extra] == (
        [((512, rank), x.dtype)] if expected else []
    )


@pytest.mark.gpu
def test_shared_factor_gradients_use_reduced_token_vectors():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("quack")
    from mlops.expert_parallel.quack.lora.shared_outer import SharedOuterExperts

    gen = torch.Generator().manual_seed(702)

    def rows(n):
        return torch.randint(-8, 9, (64, n), generator=gen).bfloat16()

    x, dy, z, dz = rows(128), rows(128), rows(32), rows(64)
    a = torch.full((1, 64, 128), float("nan"), device="cuda")
    b = torch.full((1, 128, 32), float("nan"), device="cuda")
    layer = SimpleNamespace(
        banks=[SimpleNamespace(factors=SimpleNamespace(outer_grad=t)) for t in (a, b)],
        lora=SimpleNamespace(scale=0.5),
    )
    SharedOuterExperts.outer_gradients(layer, x.cuda(), dy.cuda(), z.cuda(), dz.cuda())
    torch.testing.assert_close(a[0].cpu(), dz.float().T @ x.float(), rtol=0, atol=0)
    torch.testing.assert_close(
        b[0].cpu(), 0.5 * (dy.float().T @ z.float()), rtol=0, atol=0
    )
