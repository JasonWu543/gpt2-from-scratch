from __future__ import annotations

import math
from collections.abc import Iterable

import torch

EPS = 1e-6

def gradient_clipping(
    parameters: Iterable[torch.nn.Parameter],
    max_l2_norm: float,
    eps: float = EPS,
) -> None:
    """
    Clip gradients in-place so their combined L2 norm does not exceed max_l2_norm.

    Args:
        parameters: Iterable of parameters whose gradients should be clipped.
        max_l2_norm: Positive maximum L2 norm for the combined gradients.
        eps: Small constant for numerical stability.
    """
    params = [p for p in parameters if p.grad is not None]
    if not params:
        return

    total_norm_sq = torch.zeros(1, device=params[0].grad.device)
    for p in params:
        total_norm_sq += p.grad.pow(2).sum()

    total_norm = torch.sqrt(total_norm_sq)

    if total_norm > max_l2_norm:
        scale = max_l2_norm / (total_norm + eps)
        for p in params:
            p.grad.mul_(scale)
