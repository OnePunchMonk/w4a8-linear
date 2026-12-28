"""INT4-weight, INT8-activation linear for Apple M5 (Metal 4)."""

from typing import Optional, Tuple

import torch

from ._ops import ops

GROUP = 128


def pack_weight(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """[N, K] float weight -> (uint8 [N, K/2] INT4, float16 [N, K/128] scales), round to nearest, symmetric."""
    n, k = weight.shape
    if k % GROUP or n % 64:
        raise ValueError("need K % 128 == 0 and N % 64 == 0")
    if n == 0 or k == 0:
        raise ValueError("weight must not be empty")
    x = weight.detach().cpu().float().contiguous().reshape(n, k // GROUP, GROUP)
    s = (x.abs().amax(-1, keepdim=True) / 7).half().float()
    if not torch.isfinite(s).all():
        raise ValueError("weight has NaN/inf, or values too large for an fp16 scale")
    s = torch.where(s == 0, torch.ones_like(s), s)
    q = (x / s).round().clamp(-8, 7).to(torch.int16).reshape(n, k) & 15
    packed = (q[:, 0::2] | q[:, 1::2] << 4).to(torch.uint8)
    return packed.contiguous().to(weight.device), s[..., 0].half().contiguous().to(weight.device)


def w4a8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """x: [..., K] float16/bfloat16 on MPS; weight, scales from pack_weight. Returns [..., N] in x.dtype."""
    out = ops.w4a8_linear(x.reshape(-1, x.shape[-1]).contiguous(), weight, scales)
    out = out.reshape(*x.shape[:-1], weight.shape[0])
    if bias is None:
        return out
    if bias.shape != (weight.shape[0],):
        raise ValueError("bias must have shape [N]")
    return out + bias.to(out.dtype)
