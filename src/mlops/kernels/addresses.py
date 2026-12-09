"""Launch Triton with CUDA virtual addresses, including Linux HMM file mappings."""

import torch


def launch_addressable(kernel, grid, *args, **options):
    # Specialize on the actual tensors. The ordinary Triton tensor launcher
    # queries CU_POINTER_ATTRIBUTE_DEVICE_POINTER, which the CUDA driver does
    # not define for a pageable file mapping even on HMM-capable GPUs.
    try:
        return kernel[grid](*args, **options)
    except ValueError as error:
        if "Pointer argument cannot be accessed from Triton" not in str(error):
            raise
    compiled = kernel.warmup(*args, grid=grid, **options)
    arguments = dict(zip(kernel.arg_names, args))
    arguments.update(
        {name: value for name, value in options.items() if name in kernel.arg_names}
    )
    values = [arguments[name] for name in kernel.arg_names]
    compiled[(*grid, *(1,) * (3 - len(grid)))](
        *(v.data_ptr() if isinstance(v, torch.Tensor) else v for v in values)
    )
