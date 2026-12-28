# w4a8-linear

INT4-weight, INT8-activation linear kernel for Apple M5 (Metal 4), built with Hugging Face `kernel-builder`.

`y = x @ W.T`. Weights are stored as INT4, `x` is quantized to INT8 per row inside the kernel. Lossy, inference only.

Apple M5 Pro, 4352 rows, bfloat16, torch 2.16, macOS 27.3:

| K -> N | this kernel | torch.mm |
|---|---:|---:|
| 4608 -> 4608 | 5.2 ms | 7.4 ms |
| 4608 -> 12288 | 13.2 ms | 19.6 ms |
| 12288 -> 4608 | 14.9 ms | 20.1 ms |

## Build

Needs Nix and Xcode with the Metal toolchain.

```bash
kernel-builder build .
```

## Use

```python
from pathlib import Path
from kernels import get_local_kernel

kernel = get_local_kernel(Path("build"))
weight, scales = kernel.pack_weight(dense_weight)  # [N, K]; K % 128 == 0, N % 64 == 0
y = kernel.w4a8_linear(x, weight.to("mps"), scales.to("mps"))
```

Builds and tests pass for torch 2.10 to 2.16. License: Apache-2.0.
