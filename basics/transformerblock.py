from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from .attention import CasualMultiheadSelfAttention
from .rmsnorm import RMSNorm
from .swiglu import SwiGLU


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block with causal self-attention and SwiGLU feed-forward."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        use_rope: bool = False,
        theta: Optional[float] = None,
        max_seq_len: Optional[int] = None,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {d_ff}")

        factory_kwargs = {"device": device, "dtype": dtype}
        self.d_model = d_model
        self.num_heads = num_heads

        self.ln1 = RMSNorm(d_model=d_model, **factory_kwargs)
        self.ln2 = RMSNorm(d_model=d_model, **factory_kwargs)
        self.attn = CasualMultiheadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            use_rope=use_rope,
            theta=theta,
            max_seq_len=max_seq_len,
            **factory_kwargs,
        )
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff, **factory_kwargs)

    def forward(
        self,
        x: Tensor,
        token_positions: Optional[Tensor] = None,
    ) -> Tensor:
        if x.shape[-1] != self.d_model:
            raise ValueError(f"Expected input last dimension {self.d_model}, got {x.shape[-1]}")

        attn_in = self.ln1(x)
        attn_out = self.attn(attn_in, token_positions=token_positions)
        x = x + attn_out

        ffn_in = self.ln2(x)
        ffn_out = self.ffn(ffn_in)
        return x + ffn_out
