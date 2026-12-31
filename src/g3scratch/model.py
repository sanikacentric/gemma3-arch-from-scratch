"""Gemma 3 text decoder, written from scratch in plain PyTorch.

What makes Gemma 3 different from Llama / Mistral (each piece is marked below):

1. Interleaved attention: 5 local sliding-window layers per 1 global layer   [LOCAL/GLOBAL]
2. Two RoPE bases: 10k for local layers, 1M for global layers               [DUAL ROPE]
3. QK-norm: RMSNorm on queries and keys (replaces Gemma 2's soft-capping)   [QK-NORM]
4. "Sandwich" norms: RMSNorm before AND after attention and the MLP         [SANDWICH]
5. RMSNorm scales by (1 + w) with w initialised to zero                     [GEMMA NORM]
6. GeGLU feed-forward with tanh-approximated GELU                           [GEGLU]
7. Embeddings multiplied by sqrt(d_model), tied with the output head        [SCALED EMB]
8. head_dim decoupled from d_model; attention scale = query_pre_attn_scalar^-0.5

Parameter names intentionally mirror Hugging Face ``Gemma3ForCausalLM`` so that
weights convert in both directions with a simple prefix rename.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GemmaConfig

# --------------------------------------------------------------------------- norms


class RMSNorm(nn.Module):
    """[GEMMA NORM] y = x / rms(x) * (1 + w). Computed in float32 for stability."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))  # zero init => identity scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * (1.0 + self.weight.float())).type_as(x)


# --------------------------------------------------------------------------- rope


class RotaryEmbedding(nn.Module):
    """[DUAL ROPE] Precomputed cos/sin tables for one RoPE base frequency."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)  # (T, head_dim), "rotate_half" layout
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if int(positions.max()) >= self.cos.shape[0]:
            raise ValueError(
                f"position {int(positions.max())} exceeds max_seq_len={self.cos.shape[0]}"
            )
        return self.cos[positions], self.sin[positions]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D); cos/sin: (T, D)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return x * cos + _rotate_half(x) * sin


# --------------------------------------------------------------------------- cache


@dataclass
class LayerCache:
    """KV cache for one layer. Local layers keep only the last `sliding_window` keys."""

    k: torch.Tensor | None = None  # (B, Hkv, S, D)
    v: torch.Tensor | None = None
    pos: torch.Tensor | None = None  # (S,) absolute positions of cached keys

    def update(self, k, v, pos, window: int | None):
        if self.k is not None:
            k = torch.cat([self.k, k], dim=2)
            v = torch.cat([self.v, v], dim=2)
            pos = torch.cat([self.pos, pos], dim=0)
        full = (k, v, pos)  # what this step attends over
        if window is not None and k.shape[2] > window:
            k, v, pos = k[:, :, -window:], v[:, :, -window:], pos[-window:]
        self.k, self.v, self.pos = k, v, pos
        return full


class KVCache:
    def __init__(self, n_layers: int) -> None:
        self.layers = [LayerCache() for _ in range(n_layers)]
        self.seen = 0  # number of tokens already processed


# --------------------------------------------------------------------------- blocks


class Attention(nn.Module):
    def __init__(self, cfg: GemmaConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.is_global = cfg.is_global(layer_idx)  # [LOCAL/GLOBAL]
        self.window = None if self.is_global else cfg.sliding_window
        self.n_heads, self.n_kv, self.hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.scale = cfg.query_pre_attn_scalar**-0.5

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_eps)  # [QK-NORM]
        self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_eps)

    def forward(self, x, cos, sin, positions, cache: LayerCache | None = None):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv, self.hd).transpose(1, 2)

        q, k = self.q_norm(q), self.k_norm(k)  # [QK-NORM] before RoPE
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        k_pos = positions
        if cache is not None:
            k, v, k_pos = cache.update(k, v, positions, self.window)

        # Mask from absolute positions: causal, plus a sliding window for local layers.
        diff = positions[:, None] - k_pos[None, :]  # (T, S)
        mask = diff >= 0
        if self.window is not None:
            mask &= diff < self.window

        # Grouped-query attention: each KV head serves n_heads / n_kv query heads.
        # "native" lets PyTorch broadcast K/V (enable_gqa) instead of copying them.
        gqa = self.n_heads != self.n_kv
        if gqa and self.cfg.gqa_impl == "repeat":
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
            gqa = False
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.cfg.dropout if self.training else 0.0,
            scale=self.scale,
            enable_gqa=gqa,
        )
        out = out.transpose(1, 2).reshape(B, T, self.n_heads * self.hd)
        return self.o_proj(out)


class GeGLU(nn.Module):
    """[GEGLU] down( gelu_tanh(gate(x)) * up(x) )"""

    def __init__(self, cfg: GemmaConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_dim, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: GemmaConfig, layer_idx: int) -> None:
        super().__init__()
        self.is_global = cfg.is_global(layer_idx)
        self.self_attn = Attention(cfg, layer_idx)
        self.mlp = GeGLU(cfg)
        # [SANDWICH] four norms per block
        self.input_layernorm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.post_attention_layernorm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.pre_feedforward_layernorm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.post_feedforward_layernorm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, positions, cache=None):
        h = self.self_attn(self.input_layernorm(x), cos, sin, positions, cache)
        x = x + self.drop(self.post_attention_layernorm(h))
        h = self.mlp(self.pre_feedforward_layernorm(x))
        x = x + self.drop(self.post_feedforward_layernorm(h))
        return x


# --------------------------------------------------------------------------- model


class Gemma3(nn.Module):
    def __init__(self, cfg: GemmaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(DecoderLayer(cfg, i) for i in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.rope_local = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_local_base)
        self.rope_global = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_global_base)
        self.embed_scale = math.sqrt(cfg.d_model)  # [SCALED EMB]
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=self.cfg.init_std)

    # The output head is tied to the input embedding. [SCALED EMB]
    @property
    def lm_head_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        cache: KVCache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = input_ids.shape
        start = cache.seen if cache is not None else 0
        positions = torch.arange(start, start + T, device=input_ids.device)

        x = self.embed_tokens(input_ids)
        x = x * torch.tensor(self.embed_scale, dtype=x.dtype)

        cos_l, sin_l = self.rope_local(positions)
        cos_g, sin_g = self.rope_global(positions)
        for i, layer in enumerate(self.layers):
            cos, sin = (cos_g, sin_g) if layer.is_global else (cos_l, sin_l)
            x = layer(x, cos, sin, positions, cache.layers[i] if cache is not None else None)

        x = self.norm(x)
        if cache is not None:
            cache.seen += T

        if targets is None:
            return F.linear(x, self.lm_head_weight), None
        logits = F.linear(x, self.lm_head_weight)
        loss = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
        )
        return logits, loss
