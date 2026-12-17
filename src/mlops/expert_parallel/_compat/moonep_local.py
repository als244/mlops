"""Let independent MoonEP duplicate groups run alongside NCCL.

In MoonEP 2bd860b, each local block owns disjoint groups and synchronizes
only within that block. A cooperative launch unnecessarily waits for room
for the whole grid. Even a single resident NCCL block can prevent that.
The actual dispatch and combine kernels contain cross-rank barriers and
must retain their original launches.
"""

import hashlib
import inspect
import linecache
import textwrap


def _local_launch(module, kernel, digest):
    # Validate the device code too. A new grid barrier would invalidate this.
    checked = inspect.getsource(kernel)
    source = textwrap.dedent(inspect.getsource(kernel.__call__))
    if (
        hashlib.sha256(checked.encode()).hexdigest() != digest
        or textwrap.indent(source, "    ") not in checked
        or source.count("cooperative=True") != 1
    ):
        raise RuntimeError(f"Unsupported MoonEP revision for {kernel.__name__}")

    # Preserve the original grid, group strides and stream. CuTe inspects
    # the host function's source again when compiling the launch.
    source = source.replace("cooperative=True", "cooperative=False")
    filename = f"<mlops_local_{kernel.__name__}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = dict(vars(module))
    exec(compile(source, filename, "exec"), namespace)  # noqa: S102 -- source hash checked
    return namespace["__call__"]


def apply():
    """Prepare both replacements before installing either, once per process."""
    from moonep import combine_prologue, dispatch_epilogue

    if getattr(dispatch_epilogue, "_mlops_local_launch", False):
        return False
    dispatch = _local_launch(
        dispatch_epilogue,
        dispatch_epilogue.DispatchEpilogueKernel,
        "fbea7ad1d300d93f713238254f415fd0804b674d6cbe95143b86ae34ca2af750",
    )
    combine = _local_launch(
        combine_prologue,
        combine_prologue.CombinePrologueKernel,
        "3299008268cb3c269cc44981e89436479c37f52cbe6cc5966a5b002e7f09a678",
    )
    dispatch_epilogue.DispatchEpilogueKernel.__call__ = dispatch
    combine_prologue.CombinePrologueKernel.__call__ = combine
    dispatch_epilogue._get_compiled.cache_clear()
    combine_prologue._get_compiled.cache_clear()
    dispatch_epilogue._mlops_local_launch = True
    return True
