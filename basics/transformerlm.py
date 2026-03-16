from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from .embedding import Embedding
from .linear import Linear
from .rmsnorm import RMSNorm
from .transformerblock import TransformerBlock


class TransformerLM(nn.Module):
    """A Transformer-based language model."""

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        use_rope: bool = False,
        theta: Optional[float] = None,
    ) -> None:
        """Initializes the Transformer language model.

        Args:
            vocab_size (int): Vocabulary size for token embeddings.
            context_length (int): Maximum sequence length for positional encodings.
            num_layers (int): Number of Transformer blocks.
            d_model (int): Hidden dimension of the model.
            num_heads (int): Number of attention heads.
            d_ff (int): Hidden dimension of the feedforward layer.
            device (torch.device, optional): Device to store parameters. Defaults to None.
            dtype (torch.dtype, optional): Data type of parameters. Defaults to None.
            use_rope (bool, optional): Whether to apply RoPE. Defaults to False.
            theta (float, optional): Θ parameter for RoPE. Defaults to None.
        """
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if context_length <= 0:
            raise ValueError(f"context_length must be positive, got {context_length}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {d_ff}")
        if use_rope and theta is None:
            raise ValueError("theta must be provided when use_rope is True.")

        factory_kwargs = {"device": device, "dtype": dtype}
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.use_rope = use_rope

        self.token_embeddings = Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            **factory_kwargs,
        )
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    use_rope=use_rope,
                    theta=theta,
                    max_seq_len=context_length if use_rope else None,
                    **factory_kwargs,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model=d_model, **factory_kwargs)
        self.lm_head = Linear(d_model, vocab_size, bias=False, **factory_kwargs)

    def forward(self, input_ids: Tensor) -> Tensor:
        """Applies the Transformer language model.

        Args:
            input_ids (Tensor): Token IDs of shape (..., seq_len).

        Returns:
            Tensor: Logits of shape (..., seq_len, vocab_size).
        """
        if input_ids.shape[-1] > self.context_length:
            raise ValueError(
                f"Sequence length {input_ids.shape[-1]} exceeds context_length {self.context_length}."
            )

        x = self.token_embeddings(input_ids)
        token_positions: Optional[Tensor] = None
        if self.use_rope:
            seq_len = input_ids.shape[-1]
            pos = torch.arange(seq_len, device=x.device)
            view_shape = (1,) * (input_ids.ndim - 1) + (seq_len,)
            pos = pos.view(view_shape).expand(*input_ids.shape[:-1], seq_len)
            token_positions = pos

        for layer in self.layers:
            x = layer(x, token_positions=token_positions)

        x = self.final_norm(x)
        return self.lm_head(x)
