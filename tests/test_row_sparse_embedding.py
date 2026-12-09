"""Compact embedding VJPs coalesce rows and retain dense AdamW semantics."""

import pytest
import torch

from mlops.kernels.adamw import adamw_master_out_raw
from mlops.kernels.embedding import embedding_backward_into


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_compact_gradients_preserve_inactive_row_momentum_and_decay():
    torch.manual_seed(32)
    rows, width, capacity = 4096, 32, 8
    initial = torch.randn(rows, width)
    reference = initial.clone().requires_grad_()
    optimizer = torch.optim.AdamW([reference], lr=0.001)
    parameter = initial.cuda()
    mean, variance = torch.zeros_like(parameter), torch.zeros_like(parameter)
    step = torch.tensor(0.0)
    compact = torch.empty(2 * capacity + 1, width + 1, device="cuda")
    for tokens in ([2, 4, 2, 3, 5], [5, 4, 4, 27]):
        ids = torch.tensor(tokens, device="cuda")
        values = torch.randn(len(tokens), width, device="cuda")
        compact.zero_()
        embedding_backward_into(ids[:2], values[:2], compact, sparse=True)
        embedding_backward_into(ids[2:], values[2:], compact, sparse=True)
        assert compact[-1, 1].view(torch.int32).item() == len(set(tokens))
        assert compact.nbytes == 2244
        adamw_master_out_raw(
            parameter,
            parameter,
            compact,
            mean,
            variance,
            step,
            lr=0.001,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.01,
            maximize=False,
            fuse_scale_and_copy=True,
            out=(parameter, parameter, mean, variance, step),
        )
        reference.grad = torch.zeros_like(reference).index_add_(
            0, ids.cpu(), values.cpu()
        )
        optimizer.step()
        torch.testing.assert_close(parameter.cpu(), reference)
        torch.testing.assert_close(mean.cpu(), optimizer.state[reference]["exp_avg"])
        torch.testing.assert_close(
            variance.cpu(), optimizer.state[reference]["exp_avg_sq"]
        )


def test_overflow_is_recorded_and_duplicate_rows_share_a_slot():
    grad = torch.zeros(5, 5)
    x = torch.ones(4, 4)
    embedding_backward_into(torch.tensor([1, 2, 1, 2]), x, grad, sparse=True)
    assert grad[-1, :2].view(torch.int32).tolist() == [0, 2]
    embedding_backward_into(torch.tensor([3]), x[:1], grad, sparse=True)
    assert grad[-1, 0].view(torch.int32).item() == 1
