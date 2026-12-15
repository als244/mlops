"""The local and mapped expert paths must use the same FP32 reduction order."""

from importlib.util import find_spec

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]


@pytest.mark.parametrize("weighted", [False, True], ids=["dx", "forward"])
@pytest.mark.parametrize("width,top_k", [(80, 1), (408, 3), (2048, 8), (2560, 10)])
def test_expert_rows_match_across_local_and_mapped_layouts(width, top_k, weighted):
    from mlops.kernels.quack_moe.reduce import reduce_expert_rows

    gen = torch.Generator(device="cuda").manual_seed(321)
    tokens = 94
    n = tokens * top_k
    rows = n // 2
    x = torch.randn(n, width, generator=gen, device="cuda", dtype=torch.bfloat16)
    reverse = torch.randperm(n, generator=gen, device="cuda", dtype=torch.int32)
    scores = None
    expected = x[reverse.long()].view(tokens, top_k, width).float()
    if weighted:
        scores = torch.rand(tokens, top_k, generator=gen, device="cuda").softmax(-1)
        expected *= scores.unsqueeze(-1)
    expected = expected.sum(dim=1)

    # Adjacent ranks own equally many logical rows. Padding and encoded
    # duplicate routes change the addresses while preserving token order.
    padded = x.new_full((2, rows + 3, width), torch.nan)
    padded[:, :rows].copy_(x.view(2, rows, width))
    dst = torch.where(reverse % 3 == 0, -(reverse + 1), reverse)
    local = x.new_empty(tokens, width)
    mapped = torch.empty_like(local)
    reduce_expert_rows(x, reverse, local, top_k, scores=scores)
    reduce_expert_rows(
        padded,
        dst,
        mapped,
        top_k,
        scores=scores,
        rank_rows=rows,
        rank_pitch=padded.stride(0),
    )
    torch.testing.assert_close(mapped, local, rtol=0, atol=0)
    torch.testing.assert_close(local.float(), expected, rtol=0.004, atol=2e-5)


def test_reject_transposed_internal_output():
    from mlops.kernels.quack_moe.reduce import reduce_expert_rows

    x = torch.ones((32, 256), dtype=torch.bfloat16, device="cuda")
    reverse = torch.arange(32, dtype=torch.int32, device="cuda")
    out = x.new_empty((256, 4)).T
    with pytest.raises(ValueError, match="contiguous row buffers"):
        reduce_expert_rows(x, reverse, out, 8)


@pytest.mark.skipif(
    find_spec("quack") is None or find_spec("sonicmoe") is None,
    reason="requires the SonicMoE provider",
)
def test_prepared_sonic_records_weighted_and_unweighted_reductions():
    from mlops.kernels.quack_moe.reduce import reduce_expert_rows
    from mlops.triton_runtime._sonic import sonic_triton_calls

    x = torch.ones((32, 256), dtype=torch.bfloat16, device="cuda")
    reverse = torch.arange(32, dtype=torch.int32, device="cuda")
    out = x.new_empty((4, 256))
    weights = torch.full((32,), 0.125, dtype=torch.float32, device="cuda")
    with sonic_triton_calls().capture() as calls:
        reduce_expert_rows(x, reverse, out, 8, scores=weights)
        reduce_expert_rows(x, reverse, out, 8)
    assert len(calls) == 2
    assert len({key.function for key in calls}) == 1
