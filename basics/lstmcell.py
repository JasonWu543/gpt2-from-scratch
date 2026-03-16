from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor, nn


class LSTMCell(nn.Module):
    """A single Long Short-Term Memory cell."""

    def __init__(
        self,
        d_model: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")

        factory_kwargs = {"device": device, "dtype": dtype}
        self.d_model = d_model
        self.x_proj = nn.Linear(d_model, 4 * d_model, bias=True, **factory_kwargs)
        self.h_proj = nn.Linear(d_model, 4 * d_model, bias=True, **factory_kwargs)

    def forward(
        self,
        x: Tensor,
        state: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, Tensor]:
        if x.shape[-1] != self.d_model:
            raise ValueError(f"Expected input last dimension {self.d_model}, got {x.shape[-1]}")

        h_prev, c_prev = state if state is not None else (
            x.new_zeros(x.shape[0], self.d_model),
            x.new_zeros(x.shape[0], self.d_model),
        )

        gates = self.x_proj(x) + self.h_proj(h_prev)
        i_gate, f_gate, g_gate, o_gate = gates.chunk(4, dim=-1)

        i_gate = torch.sigmoid(i_gate)
        f_gate = torch.sigmoid(f_gate)
        o_gate = torch.sigmoid(o_gate)
        g_gate = torch.tanh(g_gate)

        c = f_gate * c_prev + i_gate * g_gate
        h = o_gate * torch.tanh(c)
        return h, c
