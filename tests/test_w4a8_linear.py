import kernels
import pytest
import torch

k = kernels.get_kernel("OnePunchMonk101010/w4a8-linear", version=1)


def reference(x, w):
    """The same W4A8 math in fp64 on the CPU."""
    n, cols = w.shape
    g = w.double().reshape(n, -1, 128)
    s = (g.abs().amax(-1, keepdim=True) / 7).float().half().double()
    s = torch.where(s == 0, torch.ones_like(s), s)
    wq = ((g / s).round().clamp(-8, 7) * s).reshape(n, cols)
    x = x.double()
    rs = x.abs().amax(-1, keepdim=True) / 127
    rs = torch.where(rs == 0, torch.ones_like(rs), rs)
    return ((x / rs).round() * rs) @ wq.T


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m,cols,n", [(1, 512, 64), (77, 1024, 192), (129, 4608, 128)])
def test_parity(dtype, m, cols, n):
    torch.manual_seed(0)
    w = torch.randn(n, cols) * 0.02
    w[0, :128] = 0  # all-zero group
    x = torch.randn(m, cols).to(dtype)
    weight, scales = k.pack_weight(w)
    y = k.w4a8_linear(x.to("mps"), weight.to("mps"), scales.to("mps"))
    assert y.shape == (m, n) and y.dtype == dtype
    ref = reference(x, w)
    assert torch.linalg.norm(y.cpu().double() - ref) / torch.linalg.norm(ref) < 5e-3


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_offset_view_and_nonfinite_rows():
    torch.manual_seed(0)
    w = torch.randn(64, 512) * 0.02
    weight, scales = (t.to("mps") for t in k.pack_weight(w))
    x = torch.randn(5, 512).half()
    base = torch.cat([torch.zeros(1).half(), x.flatten()]).to("mps")
    view = base[1:].view(5, 512)  # contiguous, but starts mid-vector
    torch.testing.assert_close(k.w4a8_linear(view, weight, scales), k.w4a8_linear(x.to("mps"), weight, scales))
    x[1, 500], x[2, 7] = float("nan"), float("inf")
    y = k.w4a8_linear(x.to("mps"), weight, scales).cpu()
    assert torch.isnan(y[1:3]).all() and torch.isfinite(y[[0, 3, 4]]).all()
