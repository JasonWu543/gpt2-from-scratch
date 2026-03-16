from __future__ import annotations

from typing import List, Optional, Tuple

import torch
from torch import Tensor, nn

from .lstmcell import LSTMCell


class LSTM(nn.Module):
    """Multi-layer LSTM network with batch-first input."""

    def __init__(
        self,
        d_model: int,
        num_layers: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")

        factory_kwargs = {"device": device, "dtype": dtype}
        self.d_model = d_model
        self.num_layers = num_layers
        self.layers = nn.ModuleList(
            [LSTMCell(d_model=d_model, **factory_kwargs) for _ in range(num_layers)]
        )

    def forward(
        self,
        x: Tensor,
        state: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (batch, seq, d_model), got {x.shape}")

        batch_size, seq_len, hidden = x.shape
        if hidden != self.d_model:
            raise ValueError(f"Expected input last dimension {self.d_model}, got {hidden}")

        if state is None:
            h_states: List[Tensor] = [
                torch.zeros(batch_size, self.d_model, device=x.device, dtype=x.dtype)
                for _ in range(self.num_layers)
            ]
            c_states: List[Tensor] = [
                torch.zeros(batch_size, self.d_model, device=x.device, dtype=x.dtype)
                for _ in range(self.num_layers)
            ]
        else:
            if len(state) != 2:
                raise ValueError("state must be a tuple of (hidden_states, cell_states)")
            h, c = state
            expected_shape = (self.num_layers, batch_size, self.d_model)
            if h.shape != expected_shape or c.shape != expected_shape:
                raise ValueError("state tensors must have shape (num_layers, batch_size, d_model)={expected_shape}, got hidden {h.shape} and cell {c.shape}")
            h_states = list(torch.unbind(h, dim=0))
            c_states = list(torch.unbind(c, dim=0))

        outputs: List[Tensor] = []
        for t in range(seq_len):
            layer_input = x[:, t, :]
            for layer_idx, cell in enumerate(self.layers):
                h_next, c_next = cell(layer_input, (h_states[layer_idx], c_states[layer_idx]))
                h_states[layer_idx] = h_next
                c_states[layer_idx] = c_next
                layer_input = h_next
            outputs.append(layer_input)

        if outputs:
            y = torch.stack(outputs, dim=1)
        else:
            y = torch.empty(batch_size, 0, self.d_model, device=x.device, dtype=x.dtype)

        next_state = (torch.stack(h_states, dim=0), torch.stack(c_states, dim=0))
        return y, next_state
