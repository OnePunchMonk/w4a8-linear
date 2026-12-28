---
library_name: kernels
{% if license %}license: {{ license }}
{% endif %}---

`y = x @ W.T` on Apple M5 GPUs, with `W` stored as INT4 (one fp16 scale per 128 weights) and `x` quantized to INT8 per row inside the kernel. Weights take about a quarter of the BF16 memory. The INT4 weights are read by the matrix hardware directly (`int4b_format`), with no unpacking pass.

**This is lossy.** Weights are rounded to 4 bits and activations to 8 bits. Inference only (no autograd). A row containing NaN or inf returns NaN.

```python
weight, scales = kernel.pack_weight(dense_weight)          # [N, K]; K % 128 == 0, N % 64 == 0
y = kernel.w4a8_linear(x, weight.to("mps"), scales.to("mps"), bias=None)   # x: fp16/bf16
```

Requirements: macOS 26+, Metal 4, a GPU with native INT4 tensor support. Tested only on an Apple M5 Pro (24 GB).

Median time, 4352 rows, bfloat16, M5 Pro, against dense `torch.mm` on MPS (measured on a `kernel-builder` build, torch 2.16, macOS 27.3):

| K -> N | this kernel | torch.mm |
|---|---:|---:|
| 4608 -> 4608 | 5.2 ms | 7.4 ms |
| 4608 -> 12288 | 13.2 ms | 19.6 ms |
| 12288 -> 4608 | 14.9 ms | 20.1 ms |

## How to use
{% if functions %}

```python
# make sure `kernels` is installed: `pip install -U kernels`
from kernels import get_kernel

# If the org / user isn't a trusted publisher, pass `trust_remote_code=True` to the
# `get_kernel` call. You can find whether this kernel is from a trusted publisher
# by going to the kernel's Hub page and finding the "Trusted publisher" status at
# the top of the page.
kernel_module = get_kernel("{{ repo_id }}", version={{ version }})
{{ functions[0] }} = kernel_module.{{ functions[0] }}

{{ functions[0] }}(...)
```
{% else %}

Usage example not available.
{% endif %}

## Available functions
{% if functions %}
{% for func in functions %}
- `{{ func }}`
{% endfor %}
{% else %}

Function list not available.
{% endif %}
{% if layers %}

## Available layers
{% for layer in layers %}
- `{{ layer }}`
{% endfor %}
{% endif %}

## Benchmarks
{% if has_benchmark %}

Benchmarking script is available for this kernel. Install as `pip install -U "kernels[benchmark]"` and run `kernels benchmark {{ repo_id }} --version {{ version }}`.
{% else %}

No benchmark available yet.
{% endif %}
{% if upstream %}

## Upstream

The original source code for this kernel comes from {{ upstream }}.
{% endif %}
{% if source %}

## Source

The kernel-builder formatted source for this kernel is available at {{ source }}.
{% endif %}
