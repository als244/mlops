"""The tiled Q/K RMSNorm keeps the learned-gain and zero-centered VJPs."""

import pytest
import torch

from mlops.providers.builtin import rms_norm as builtin
from mlops.providers.native_torch import rms_norm as reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("width", (79, 128, 256))
@pytest.mark.parametrize("zero_centered", (False, True))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
def test_rms_norm_short_rows(width, zero_centered, dtype):
    torch.manual_seed(3624)
    x = torch.randn(3, 35, width, device="cuda", dtype=dtype)
    # A separate gain for the feature axis is shared across all heads.
    weight = torch.randn(width, device="cuda", dtype=torch.float32)
    dy = torch.randn_like(x)
    y, rstd = builtin.forward(x, weight, 1e-6, zero_centered)
    want_y, want_rstd = reference.forward(x, weight, 1e-6, zero_centered)
    dx, dw = builtin.backward(dy, x, weight, rstd, torch.float32, zero_centered)
    want_dx, want_dw = reference.backward(dy, x, weight, want_rstd, zero_centered)
    tol = 0.008 if dtype == torch.bfloat16 else 2e-5
    torch.testing.assert_close(y.float(), want_y.float(), atol=2e-5, rtol=tol)
    torch.testing.assert_close(rstd, want_rstd, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(dx, want_dx, atol=2e-5, rtol=tol)
    # In ordinary BF16 mode reference.backward sums BF16 products in the
    # activation dtype before converting them to the gain dtype.
    if dtype == torch.bfloat16 and not zero_centered:
        normalized = (x.float() * want_rstd.view(3, 35, 1)).to(dtype)
        want_dw = (normalized * dy).float().sum((0, 1))
    torch.testing.assert_close(dw, want_dw, atol=3e-5, rtol=2e-5)
    assert y.shape == x.shape and dx.shape == x.shape
    assert dw.dtype == torch.float32
