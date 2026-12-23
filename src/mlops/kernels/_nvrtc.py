"""Load a runtime-compiled CUDA kernel on the caller's device."""

import torch


def compile_kernel(device, source, name, **options):
    compile_cuda = getattr(torch.cuda, "_compile_kernel", None)
    if compile_cuda is None:
        return None
    with torch.cuda.device(device):
        # A fresh autograd thread can report device 0 with no current
        # driver context. The guard skips that same-device transition,
        # but cuModuleLoadData requires a current context.
        torch.cuda.set_device(device)
        return compile_cuda(source, name, **options)
