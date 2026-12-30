"""CUDA streams, tensor lifetimes and NVTX scopes for the single scheduler."""

from contextlib import contextmanager

import torch

from .communication import _walk_tensors


class Streams:
    def __init__(self, runtime, inputs):
        self.r = runtime
        self.main = torch.cuda.current_stream(runtime.device)
        # With one chunk and no shared expert, dispatch, GEMMs and combine
        # form a single dependency chain. Keep its allocations on the caller
        # stream: recording every temporary on a second stream delays reuse
        # for as many layers as the host can queue. Only the down-projection
        # reduction can run concurrently with other work in this case.
        pipeline = runtime.overlap_enabled and (
            runtime.cfg.num_chunks > 1 or runtime.cfg.num_shared_experts > 0
        )
        self.reduction = (
            runtime.buffer._comm_stream if runtime.overlap_enabled else self.main
        )
        self.comm = self.reduction if pipeline else self.main
        self.transfer = runtime.transfer_stream if pipeline else self.main
        self.lanes = tuple(dict.fromkeys((self.main, self.comm, self.transfer)))
        self.record(inputs)
        if len(self.lanes) > 1:
            entry = self.main.record_event()
            for stream in self.lanes[1:]:
                stream.wait_event(entry)

    def record(self, value):
        for tensor in _walk_tensors(value):
            if tensor.is_cuda and not any(
                base <= tensor.data_ptr() < base + size
                for base, size in self.r.external_storage_extents
            ):
                for stream in self.lanes:
                    tensor.record_stream(stream)
        return value

    @contextmanager
    def annotation(self, label, lane):
        """Nested chunk/lane attribution without introducing device waits."""
        if not self.r.cfg.profile_ranges:
            yield
            return
        parts = label.split(".", 2)
        if len(parts) == 3 and parts[1].isdigit():
            with (
                torch.cuda.nvtx.range(
                    f"moon_quack/{parts[0]}/chunk{int(parts[1]):03d}"
                ),
                torch.cuda.nvtx.range(f"moon_quack/chunk_stream/{lane}"),
                torch.cuda.nvtx.range("moon_quack/chunks/" + label),
            ):
                yield
        else:
            with torch.cuda.nvtx.range("moon_quack/chunks/" + label):
                yield

    def range(self, label, *, communication=False):
        stream = self.comm if communication else self.main
        return self._range(label, stream, communication)

    @contextmanager
    def _range(self, label, stream, communication):
        with torch.cuda.stream(stream):
            hook = getattr(self.r, "_test_delay_hook", None)
            if hook is not None:
                hook(label, self.main, stream if communication else self.comm)
            with self.annotation(
                label, "local_communication" if communication else "compute"
            ):
                yield

    def down_reduce(self, label):
        if self.reduction is not self.main:
            self.reduction.wait_stream(self.main)
        return self._range(label, self.reduction, True)

    def join_gradients(self):
        # The next peer barrier needs both branches. In the single-chunk
        # case the reduction borrows the plan and gradient bank only until
        # this join on their owner stream, including during error unwinding.
        if self.comm is not self.main:
            self.comm.wait_stream(self.main)
        elif self.reduction is not self.main:
            self.main.wait_stream(self.reduction)

    @contextmanager
    def bulk(self, label):
        with torch.cuda.stream(self.transfer), self.annotation(label, "bulk_transfer"):
            yield

    def finish(self, value):
        for stream in reversed(self.lanes[1:]):
            self.main.wait_event(stream.record_event())
        self.record(value)
