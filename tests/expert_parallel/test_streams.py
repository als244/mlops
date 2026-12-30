"""Check the stream dependencies without CUDA or MoonEP installed."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from mlops.expert_parallel.quack.streams import Streams


@pytest.mark.parametrize(
    ("chunks", "shared", "overlap"),
    [(1, 0, True), (1, 1, True), (2, 0, True), (1, 0, False), (2, 1, False)],
)
def test_routed_temporaries_and_reduction_order(monkeypatch, chunks, shared, overlap):
    main, comm = Mock(), Mock()
    transfer = Mock() if chunks > 1 else comm
    runtime = SimpleNamespace(
        device="cuda",
        cfg=SimpleNamespace(
            num_chunks=chunks, num_shared_experts=shared, profile_ranges=False
        ),
        overlap_enabled=overlap,
        buffer=SimpleNamespace(_comm_stream=comm),
        transfer_stream=transfer,
        external_storage_extents=(),
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: main)
    select = Mock(side_effect=nullcontext)
    monkeypatch.setattr(torch.cuda, "stream", select)
    streams = Streams(runtime, ())
    temporary = Mock(spec=torch.Tensor, is_cuda=True)
    streams.record(temporary)

    # The single routed chunk must allow immediate main-stream reuse, even
    # when its backward launches a reduction on the communication stream.
    expected = [main]
    if overlap and (chunks > 1 or shared):
        expected.append(comm)
        if chunks > 1:
            expected.append(transfer)
    assert temporary.record_stream.call_args_list == [call(s) for s in expected]
    assert streams.comm is (comm if len(expected) > 1 else main)
    assert streams.transfer is expected[-1]

    with streams.range("fwd.0.dispatch_prepare", communication=True):
        select.assert_called_with(streams.comm)
    with streams.bulk("fwd.0.dispatch_transfer"):
        select.assert_called_with(streams.transfer)
    with streams.down_reduce("bwd.0.down_reduce"):
        select.assert_called_with(comm if overlap else main)
        if overlap:
            comm.wait_stream.assert_called_once_with(main)
        main.wait_stream.assert_not_called()
    with streams.range("bwd.0.up_weight_gradient"):
        select.assert_called_with(main)
        main.wait_stream.assert_not_called()
    streams.join_gradients()
    if not overlap:
        comm.wait_stream.assert_not_called()
        main.wait_stream.assert_not_called()
    elif len(expected) == 1:
        main.wait_stream.assert_called_once_with(comm)
    else:
        assert comm.wait_stream.call_args_list == [call(main), call(main)]
        main.wait_stream.assert_not_called()
