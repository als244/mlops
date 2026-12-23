"""Ordered c10d collectives, process-group bindings and dispatcher registrations."""

from threading import Lock

import torch
import torch.distributed as dist

from ...dispatch.costs import flop_formula

_groups = {}
_lock = Lock()


class ContextGroup:
    """Bind an ordered process group for the lifetime of the captured program."""

    def __init__(self, name: str, group: dist.ProcessGroup):
        if not name or group is None or dist.get_world_size(group) < 2:
            raise ValueError("context exchange requires a named multi-rank group")
        self.name = name
        self.group = group
        with _lock:
            if name in _groups:
                raise ValueError(f"context group {name!r} is already registered")
            _groups[name] = self

    def close(self):
        with _lock:
            if _groups.get(self.name) is self:
                del _groups[self.name]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _group(name, size):
    binding = _groups.get(name)
    if binding is None:
        raise RuntimeError(f"context group {name!r} has not been bound")
    if dist.get_world_size(binding.group) != size:
        raise ValueError("context group width differs from the captured exchange")
    return binding.group


@torch.library.custom_op("mlops::context_exchange", mutates_args=())
def exchange(x: torch.Tensor, name: str) -> torch.Tensor:
    """Transpose peer and destination axes, with destination leading locally."""
    group = _group(name, x.shape[0])
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    # Request a Work handle so c10d exposes the NCCL timing events to
    # profilers. Wait on the current stream before consuming the result.
    work = dist.all_to_all_single(out, x.contiguous(), group=group, async_op=True)
    work.wait()
    return out


@exchange.register_fake
def _exchange_fake(x, name):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _setup(ctx, inputs, output):
    ctx.name = inputs[1]


def _backward(ctx, grad):
    # Each element goes to exactly one rank. The transpose is self-adjoint.
    return exchange(grad.contiguous(), ctx.name), None


exchange.register_autograd(_backward, setup_context=_setup)


@flop_formula(exchange)
def _exchange_flops(x, name, *, out_val):
    return 0


@torch.library.custom_op("mlops::context_sum", mutates_args=())
def sum_detached(x: torch.Tensor, size: int, name: str) -> torch.Tensor:
    result = x.clone(memory_format=torch.contiguous_format)
    work = dist.all_reduce(result, group=_group(name, size), async_op=True)
    work.wait()
    return result


@sum_detached.register_fake
def _sum_fake(x, size, name):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@flop_formula(sum_detached)
def _sum_flops(x, size, name, *, out_val):
    return 0


def _row_shape(x, size, *, scatter):
    if size < 2 or x.ndim < 1 or x.shape[0] == 0 or (scatter and x.shape[0] % size):
        raise ValueError("context gather requires equal nonempty row shards")
    rows = x.shape[0] // size if scatter else x.shape[0] * size
    return (rows, *x.shape[1:])


@torch.library.custom_op("mlops::context_gather", mutates_args=())
def gather(x: torch.Tensor, size: int, name: str) -> torch.Tensor:
    """Gather equal contiguous shards in context rank order."""
    out = x.new_empty(_row_shape(x, size, scatter=False))
    work = dist.all_gather_single(
        out, x.contiguous(), group=_group(name, size), async_op=True
    )
    work.wait()
    return out


@gather.register_fake
def _gather_fake(x, size, name):
    return x.new_empty(_row_shape(x, size, scatter=False))


@torch.library.custom_op("mlops::context_reduce_scatter", mutates_args=())
def reduce_rows(x: torch.Tensor, size: int, name: str) -> torch.Tensor:
    """Sum contributions from every query owner back to the source rows."""
    out = x.new_empty(_row_shape(x, size, scatter=True))
    work = dist.reduce_scatter_single(
        out, x.contiguous(), group=_group(name, size), async_op=True
    )
    work.wait()
    return out


@reduce_rows.register_fake
def _reduce_fake(x, size, name):
    return x.new_empty(_row_shape(x, size, scatter=True))


def _row_setup(ctx, inputs, output):
    _, ctx.size, ctx.name = inputs


def _gather_backward(ctx, grad):
    return reduce_rows(grad.contiguous(), ctx.size, ctx.name), None, None


def _reduce_backward(ctx, grad):
    return gather(grad.contiguous(), ctx.size, ctx.name), None, None


gather.register_autograd(_gather_backward, setup_context=_row_setup)
reduce_rows.register_autograd(_reduce_backward, setup_context=_row_setup)


@flop_formula(gather)
def _gather_flops(x, size, name, *, out_val):
    return 0


@flop_formula(reduce_rows)
def _reduce_flops(x, size, name, *, out_val):
    return x.numel() // size * (size - 1)


@torch.library.custom_op("mlops::context_shift", mutates_args=())
def shift(x: torch.Tensor, size: int, name: str, reverse: bool) -> torch.Tensor:
    """Send a suffix one hop around the context group, or its adjoint."""
    group = _group(name, size)
    rank = dist.get_rank(group)
    send = [0] * size
    receive = [0] * size
    step = -1 if reverse else 1
    send[(rank + step) % size] = receive[(rank - step) % size] = x.shape[0]
    out = x.new_empty(x.shape)
    work = dist.all_to_all_single(
        out, x.contiguous(), receive, send, group=group, async_op=True
    )
    work.wait()
    return out


@shift.register_fake
def _shift_fake(x, size, name, reverse):
    return x.new_empty(x.shape)


def _shift_setup(ctx, inputs, output):
    _, ctx.size, ctx.name, ctx.reverse = inputs


def _shift_backward(ctx, grad):
    return (
        shift(grad.contiguous(), ctx.size, ctx.name, not ctx.reverse),
        None,
        None,
        None,
    )


shift.register_autograd(_shift_backward, setup_context=_shift_setup)


@flop_formula(shift)
def _shift_flops(x, size, name, reverse, *, out_val):
    return 0


def query_start(name, rows, total=None):
    """Resolve a local query interval inside an opaque kernel launch.

    Group order is fixed at resource binding. No CPU inspection of token
    metadata, no rank specialization in the exported graph.
    """
    if not name:
        if total is not None and total != rows:
            raise ValueError("unequal query and key rows require a context group")
        return 0
    binding = _groups.get(name)
    if binding is None:
        raise RuntimeError(f"context group {name!r} has not been bound")
    if total is not None and total != rows * dist.get_world_size(binding.group):
        raise ValueError("key rows must cover the whole context group")
    return dist.get_rank(binding.group) * rows
