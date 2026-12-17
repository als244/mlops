"""Check the local launch rewrite without a CUDA or MoonEP installation."""

import hashlib
import inspect
from types import ModuleType

import pytest

from mlops.expert_parallel._compat.moonep_local import _local_launch


class _LocalKernel:
    def __call__(self, stream):
        return self.kernel(grid=(self.num_sms, 1, 1), stream=stream, cooperative=True)

    def kernel(self, *, grid, stream, cooperative):
        return grid, stream, cooperative


def test_independent_launch_preserves_grid_and_stream():
    source = inspect.getsource(_LocalKernel)
    digest = hashlib.sha256(source.encode()).hexdigest()
    launch = _local_launch(ModuleType("local"), _LocalKernel, digest)
    kernel = _LocalKernel()
    stream = object()
    for kernel.num_sms in (32, 132):
        assert launch(kernel, stream) == ((kernel.num_sms, 1, 1), stream, False)
        assert kernel(stream) == ((kernel.num_sms, 1, 1), stream, True)


def test_host_launch_alone_cannot_authorize_a_changed_device_kernel():
    host_only = inspect.getsource(_LocalKernel.__call__)
    digest = hashlib.sha256(host_only.encode()).hexdigest()
    with pytest.raises(RuntimeError, match="Unsupported MoonEP revision"):
        _local_launch(ModuleType("local"), _LocalKernel, digest)
