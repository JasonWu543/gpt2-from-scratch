from __future__ import annotations

import torch
from torch import Tensor


def cross_entropy_loss(
    inputs: Tensor,
    targets: Tensor,
) -> Tensor:
    """
    Compute the mean cross-entropy between logits and target indices.

    Args:
        inputs: Tensor of shape (*batch_dims, vocab_size) containing logits.
        targets: Tensor of shape (*batch_dims,) containing class indices.

    Returns:
        Scalar tensor with the average cross-entropy loss.
    """
    if inputs.ndim != 2:
        raise ValueError(f"inputs must be 2D (batch, vocab); got shape {inputs.shape}")
    if targets.ndim != 1:
        raise ValueError(f"targets must be 1D batch indices; got shape {targets.shape}")
    if inputs.shape[-2] != targets.shape[-1]:
        raise ValueError(
            f"inputs.shape[-2] {inputs.shape[-2]} != targets.shape[-1] {targets.shape[-1]}"
        )

    logits = inputs.float()
    log_probs = logits - logits.logsumexp(dim=-1, keepdim=True)
    batch_idx = torch.arange(inputs.size(0), device=inputs.device)
    loss = -log_probs[batch_idx, targets.long()].mean()
    return loss.to(inputs.dtype)
