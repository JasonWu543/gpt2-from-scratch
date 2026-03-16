from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn

from .linear import Linear
from .rope import RoPE
from .softmax import softmax

def _validate_projection_shapes(query: Tensor, key: Tensor, value: Tensor) -> None:
    if query.shape[-1] != key.shape[-1]:
        raise ValueError(
            f"Query and key must share the same feature dimension, "
            f"got {query.shape[-1]} and {key.shape[-1]}."
        )
    if key.shape[-2] != value.shape[-2]:
        raise ValueError(
            f"Key and value sequence lengths must match, got "
            f"{key.shape[-2]} and {value.shape[-2]}."
        )
    if query.shape[:-2] != key.shape[:-2] or key.shape[:-2] != value.shape[:-2]:
        raise ValueError(
            "Query, key, and value must share the same leading batch dimensions."
        )

def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Optional[Tensor] = None,
) -> Tensor:
    """Scaled dot-product attention.

    Args:
        query: Tensor of shape (..., seq_len_q, d_k).
        key: Tensor of shape (..., seq_len_k, d_k).
        value: Tensor of shape (..., seq_len_k, d_v).
        mask: Optional boolean tensor broadcastable to (..., seq_len_q, seq_len_k)
            indicating which key positions each query may attend to.

    Returns:
        Tensor of shape (..., seq_len_q, d_v).
    """
    _validate_projection_shapes(query, key, value)

    d_k = query.shape[-1]
    if d_k == 0:
        raise ValueError("Attention head dimension must be positive.")

    scale = 1.0 / math.sqrt(d_k)
    scores = torch.matmul(query, key.transpose(-1, -2)) * scale

    attn_mask: Optional[Tensor] = None
    if mask is not None:
        attn_mask = mask.to(dtype=torch.bool, device=scores.device)
        scores = scores.masked_fill(~attn_mask, torch.finfo(scores.dtype).min)

    attn_weights = softmax(scores, dim=-1)

    if attn_mask is not None:
        attn_weights = attn_weights.masked_fill(~attn_mask, 0.0)
        denom = attn_weights.sum(dim=-1, keepdim=True)
        attn_weights = attn_weights / denom.clamp_min(torch.finfo(attn_weights.dtype).tiny)

    return torch.matmul(attn_weights, value)


class ScaledDotProductAttention(nn.Module):
    """Module wrapper for scaled dot-product attention."""

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        return scaled_dot_product_attention(query, key, value, mask)


class CasualMultiheadSelfAttention(nn.Module):
    """Causal multi-head self-attention with optional RoPE."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        use_rope: bool = False,
        theta: Optional[float] = None,
        max_seq_len: Optional[int] = None,
    ) -> None:
        super().__init__()
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})."
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.use_rope = use_rope

        factory_kwargs = {"device": device, "dtype": dtype}
        self.q_proj = Linear(d_model, d_model, bias=False, **factory_kwargs)
        self.k_proj = Linear(d_model, d_model, bias=False, **factory_kwargs)
        self.v_proj = Linear(d_model, d_model, bias=False, **factory_kwargs)
        self.o_proj = Linear(d_model, d_model, bias=False, **factory_kwargs)

        if use_rope:
            if theta is None or max_seq_len is None:
                raise ValueError("RoPE requires both theta and max_seq_len to be provided.")
            self.rope = RoPE(theta=theta, d_k=self.head_dim, max_seq_len=max_seq_len, device=device)
        else:
            self.rope = None

        self._mask_cache: dict[tuple[torch.device, int], Tensor] = {}

    @staticmethod
    def _split_heads(x: Tensor, num_heads: int, head_dim: int) -> Tensor:
        x = x.reshape(*x.shape[:-1], num_heads, head_dim)
        return x.transpose(-3, -2)

    @staticmethod
    def _merge_heads(x: Tensor, num_heads: int) -> Tensor:
        x = x.transpose(-3, -2).contiguous()
        return x.reshape(*x.shape[:-2], num_heads * x.shape[-1])

    def _get_causal_mask(self, seq_len: int, device: torch.device) -> Tensor:
        key = (device, seq_len)
        mask = self._mask_cache.get(key)
        if mask is None or mask.device != device:
            mask = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).tril()
            self._mask_cache[key] = mask
        return mask

    def forward(
        self,
        x: Tensor,
        token_positions: Optional[Tensor] = None,
    ) -> Tensor:
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected input last dimension {self.d_model}, got {x.shape[-1]}"
            )

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = self._split_heads(q, self.num_heads, self.head_dim)
        k = self._split_heads(k, self.num_heads, self.head_dim)
        v = self._split_heads(v, self.num_heads, self.head_dim)

        if self.use_rope:
            if token_positions is None:
                raise ValueError("token_positions must be provided when use_rope is True.")
            token_positions = token_positions.to(device=x.device)
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)

        seq_len = x.shape[-2]
        mask = self._get_causal_mask(seq_len, x.device)

        attn_output = scaled_dot_product_attention(q, k, v, mask=mask)
        attn_output = self._merge_heads(attn_output, self.num_heads)
        return self.o_proj(attn_output)