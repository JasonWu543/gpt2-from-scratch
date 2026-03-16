from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn

from .embedding import Embedding
from .linear import Linear
from .lstm import LSTM


class LSTMLM(nn.Module):
    """LSTM-based language model."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        """Initializes the LSTM language model."""
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")

        factory_kwargs = {"device": device, "dtype": dtype}
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers

        self.token_embeddings = Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            **factory_kwargs,
        )
        self.lstm = LSTM(
            d_model=d_model,
            num_layers=num_layers,
            **factory_kwargs,
        )
        self.lm_head = Linear(
            d_model,
            vocab_size,
            bias=False,
            **factory_kwargs,
        )

    def forward(
        self,
        input_ids: Tensor,
        state: Optional[Tuple[Tensor, Tensor]] = None,
        *,
        return_state: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Tuple[Tensor, Tensor]]]:
        """Applies the LSTM language model.

        Args:
            input_ids (Tensor): Token IDs of shape (batch_size, seq_len).
            state (tuple[Tensor, Tensor], optional): Tuple of
                (hidden_states, cell_states), each of shape
                (num_layers, batch_size, d_model). Defaults to None.
            return_state (bool, optional): If True, also returns the next LSTM state.

        Returns:
            Tensor | tuple: Logits of shape (batch_size, seq_len, vocab_size) and,
                if requested, the next LSTM state.
        """
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids (batch, seq), got {input_ids.shape}")

        embeddings = self.token_embeddings(input_ids)
        lstm_output, next_state = self.lstm(embeddings, state)
        logits = self.lm_head(lstm_output)
        if return_state:
            return logits, next_state
        return logits
