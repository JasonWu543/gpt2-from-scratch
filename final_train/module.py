import math
from typing import Optional

import torch
import torch.nn as nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


class Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(in_features, out_features, device=device, dtype=dtype)
        )
        self.bias = nn.Parameter(torch.zeros(out_features, device=device, dtype=dtype))
        std = math.sqrt(2.0 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight + self.bias


class Embedding(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.embedding = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype)
        )
        nn.init.normal_(self.embedding, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding[token_ids]


class RMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-6,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.float()
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        x = x * rms * self.scale
        return x.to(orig_dtype)


class SwiGLU(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        hidden_dim = d_ff * 2 // 3
        hidden_dim = max(1, hidden_dim)
        self.w1 = Linear(d_model, hidden_dim, device=device, dtype=dtype)
        self.w2 = Linear(hidden_dim, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, hidden_dim, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = torch.nn.functional.silu(self.w1(x))
        value = self.w3(x)
        return self.w2(gate * value)


class RoPE(nn.Module):
    def __init__(
        self,
        theta: float,
        head_dim: int,
        max_seq_len: int,
        device: Optional[torch.device],
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head dimension.")
        self.head_dim = head_dim
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", positions, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos", torch.cos(emb), persistent=False)
        self.register_buffer("sin", torch.sin(emb), persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        cos = self.cos[positions].unsqueeze(0).unsqueeze(0)
        sin = self.sin[positions].unsqueeze(0).unsqueeze(0)
        return x * cos + rotate_half(x) * sin


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        rope: Optional[RoPE],
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.rope = rope
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.out_proj = Linear(d_model, d_model, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        token_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.size()
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        def shape_attention(t: torch.Tensor) -> torch.Tensor:
            return t.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        q = shape_attention(q)
        k = shape_attention(k)
        v = shape_attention(v)

        if self.rope is not None and token_positions is not None:
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)
        mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool))
        attn_scores = attn_scores.masked_fill(~mask, float("-inf"))
        attn_probs = torch.softmax(attn_scores, dim=-1)
        context = torch.matmul(attn_probs, v)
        context = context.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.out_proj(context)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        context_length: int,
        rope_theta: float,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        rope = RoPE(rope_theta, d_model // num_heads, context_length, device)
        self.mha = MultiHeadSelfAttention(d_model, num_heads, rope, device, dtype)
        self.swiglu = SwiGLU(d_model, d_ff, device, dtype)
        self.norm1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.norm2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.register_buffer(
            "token_positions", torch.arange(context_length, device=device), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pos = self.token_positions[: x.size(1)]
        residual = x
        x = self.norm1(x)
        x = self.mha(x, pos)
        x = x + residual
        residual = x
        x = self.norm2(x)
        x = self.swiglu(x)
        x = x + residual
        return x


class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.context_length = context_length
        self.token_embedding = Embedding(vocab_size, d_model, device, dtype)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model,
                    num_heads,
                    d_ff,
                    context_length,
                    rope_theta,
                    device,
                    dtype,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = RMSNorm(d_model, device=device, dtype=dtype)
        self.head = Linear(d_model, vocab_size, device=device, dtype=dtype)

        self.to(device=device, dtype=dtype)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.token_embedding(token_ids)
        for block in self.layers:
            x = block(x)
        x = self.norm(x)
        return self.head(x)

    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        if prompt_tokens.dim() == 1:
            prompt_tokens = prompt_tokens.unsqueeze(0)
        device = next(self.parameters()).device
        tokens = prompt_tokens.to(device)
        for _ in range(max_new_tokens):
            tokens_condensed = tokens[:, -self.context_length :]
            logits = self(tokens_condensed)
            logits = logits[:, -1, :]
            logits = logits / max(temperature, 1e-5)
            probs = torch.softmax(logits, dim=-1)
            next_token = sample_top_p(probs, top_p)
            tokens = torch.cat([tokens, next_token], dim=1)
        return tokens


class LSTMLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.lstm = nn.LSTM(
            d_model,
            d_model,
            num_layers=num_layers,
            batch_first=True,
            device=device,
            dtype=dtype,
        )
        self.head = nn.Linear(d_model, vocab_size, device=device, dtype=dtype)
        self.to(device=device, dtype=dtype)

    def forward(self, token_ids: torch.Tensor, state: Optional[tuple] = None):
        x = self.embedding(token_ids)
        x, state = self.lstm(x, state)
        logits = self.head(x)
        return logits, state

    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        if prompt_tokens.dim() == 1:
            prompt_tokens = prompt_tokens.unsqueeze(0)
        device = next(self.parameters()).device
        tokens = prompt_tokens.to(device)
        logits, state = self(tokens, None)
        next_input = tokens[:, -1:]
        for step in range(max_new_tokens):
            if step == 0:
                step_logits = logits[:, -1, :]
            else:
                step_logits, state = self(next_input, state)
                step_logits = step_logits[:, -1, :]
            step_logits = step_logits / max(temperature, 1e-5)
            probs = torch.softmax(step_logits, dim=-1)
            next_token = sample_top_p(probs, top_p)
            tokens = torch.cat([tokens, next_token], dim=1)
            next_input = next_token
        return tokens


def sample_top_p(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p <= 0 or top_p >= 1:
        return torch.multinomial(probs, num_samples=1)
    sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    mask = cumulative > top_p
    mask[..., 0] = False
    sorted_probs = torch.where(mask, torch.zeros_like(sorted_probs), sorted_probs)
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
    next_indices = torch.multinomial(sorted_probs, num_samples=1)
    return sorted_indices.gather(-1, next_indices)
