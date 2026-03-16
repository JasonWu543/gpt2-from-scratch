from __future__ import annotations

from typing import Optional

import torch
from torch import nn

class RoPE(nn.Module):
    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        if d_k % 2 != 0:
            raise ValueError(f"d_k must be even for RoPE, got {d_k}")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")

        dtype = torch.float32
        pair_indices = torch.arange(0, d_k, 2, device=device, dtype=dtype)
        inv_freq = theta ** (-pair_indices / d_k)

        positions = torch.arange(max_seq_len, device=device, dtype=dtype)
        angles = positions[:, None] * inv_freq[None, :]

        cos = torch.cos(angles)
        sin = torch.sin(angles)

        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self._half_dim = d_k // 2

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.d_k:
            raise ValueError(f"Expected last dimension {self.d_k}, got {x.shape[-1]}")
        target_shape = x.shape[:-1]
        token_positions = token_positions.to(device=x.device)
        token_positions = self._align_token_positions(token_positions, target_shape)
        token_positions = token_positions.long()
        if torch.any(token_positions >= self.max_seq_len):
            raise ValueError(
                f"token_positions contain index >= max_seq_len ({self.max_seq_len})"
            )

        flat_positions = token_positions.reshape(-1)
        cos = self.cos_cached.index_select(0, flat_positions)
        sin = self.sin_cached.index_select(0, flat_positions)
        cos = cos.view(*target_shape, self._half_dim).to(dtype=x.dtype, device=x.device)
        sin = sin.view(*target_shape, self._half_dim).to(dtype=x.dtype, device=x.device)

        x_pairs = x.reshape(*target_shape, self._half_dim, 2)
        x_even = x_pairs[..., 0]
        x_odd = x_pairs[..., 1]

        rotated_even = x_even * cos - x_odd * sin
        rotated_odd = x_odd * cos + x_even * sin

        return torch.stack((rotated_even, rotated_odd), dim=-1).reshape_as(x)

    @staticmethod
    def _align_token_positions(
        token_positions: torch.Tensor, target_shape: tuple[int, ...]
    ) -> torch.Tensor:
        if token_positions.ndim > len(target_shape):
            raise ValueError(
                f"token_positions shape {token_positions.shape} is not broadcastable to {target_shape}"
            )

        tp_shape = list(token_positions.shape)
        tp_index = 0
        resized_shape: list[int] = []
        for dim in target_shape:
            if tp_index < len(tp_shape) and (
                tp_shape[tp_index] == dim or tp_shape[tp_index] == 1
            ):
                resized_shape.append(tp_shape[tp_index])
                tp_index += 1
            else:
                resized_shape.append(1)
        if tp_index != len(tp_shape):
            raise ValueError(
                f"token_positions shape {tuple(tp_shape)} is not broadcastable to {target_shape}"
            )
        return token_positions.reshape(resized_shape).expand(target_shape)