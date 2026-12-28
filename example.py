import torch
from kernels import get_local_kernel
from pathlib import Path

kernel = get_local_kernel(Path("build"))
x = torch.randn(16, 1024, dtype=torch.bfloat16, device="mps")
w = torch.randn(64, 1024) * 0.02
weight, scales = kernel.pack_weight(w)
y = kernel.w4a8_linear(x, weight.to("mps"), scales.to("mps"))
print(y.shape, ((y.float().cpu() - x.float().cpu() @ w.T).norm() / (x.float().cpu() @ w.T).norm()).item())
