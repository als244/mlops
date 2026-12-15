"""Check the shared-outer combine against exact dyadic sums, without NVLink."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.gpu
@pytest.mark.parametrize(
    "width,rank,top_k,reuse", [(2048, 32, 8, True), (384, 48, 5, False)]
)
def test_weighted_rows_before_rounding_and_shared_projection(width, rank, top_k, reuse):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from mlops.expert_parallel.quack.lora.combine import SharedDown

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
    scores = torch.cat([torch.zeros_like(p), p]).cuda()

    def reference(x):
        # Integer products and sums are representable exactly in FP32.
        return (x[owner, slot].float() * p[..., None]).sum(1).bfloat16()

    expected = torch.addmm(
        reference(base).float(), reference(low).float(), b.float().T, alpha=0.5
    )
    premature = (base[owner, slot].float() * p[..., None]).bfloat16()
    assert not torch.equal(premature.float().sum(1).bfloat16(), reference(base))

    buf = torch.full(
        (2, pitch, width), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    buf[:, :rows].copy_(base)
    local = buf[0, :rows]
    ctx = {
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

    down = SharedDown(local if reuse else base[0].cuda(), low[0].cuda(), b.cuda(), 0.5)
    if not reuse:
        local.fill_(float("nan"))
    combined, released = down.combine(streams, chunk, scores, sync)
    released.synchronize()
    result = SharedDown.project([combined])
    assert len(barriers) == 4
    assert torch.isnan(buf[:, rows:]).all()
    torch.testing.assert_close(result.cpu(), expected.bfloat16(), rtol=0, atol=0)
