"""Model configuration for G3Scratch, a from-scratch Gemma 3 text decoder.

Every field maps 1:1 to a knob described in the Gemma 3 technical report
(Gemma Team, Google DeepMind, 2025, arXiv:2503.19786) and to the matching
field of Hugging Face's ``Gemma3TextConfig`` (see ``g3scratch.hf_export``).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class GemmaConfig:
    # Vocabulary / sizes
    vocab_size: int = 8192
    d_model: int = 256  # HF: hidden_size
    n_layers: int = 6  # HF: num_hidden_layers
    n_heads: int = 4  # HF: num_attention_heads
    n_kv_heads: int = 1  # HF: num_key_value_heads (GQA; 1 == multi-query)
    head_dim: int = 64  # decoupled from d_model, as in Gemma
    ffn_dim: int = 1024  # HF: intermediate_size (GeGLU hidden size)

    # Gemma 3 attention layout: 5 local (sliding-window) layers per 1 global layer
    sliding_window: int = 128
    global_every: int = 6  # layer i is global iff (i + 1) % global_every == 0

    # Two RoPE frequencies: short-range for local layers, long-range for global
    rope_local_base: float = 10_000.0
    rope_global_base: float = 1_000_000.0
    max_seq_len: int = 512

    rms_eps: float = 1e-6
    query_pre_attn_scalar: int | None = None  # defaults to head_dim
    init_std: float = 0.02
    dropout: float = 0.0
    # "native": PyTorch broadcasts shared K/V heads (enable_gqa=True, no copies).
    # "repeat": explicit repeat_interleave of K/V (the classic way; kept for benchmarking).
    gqa_impl: str = "native"

    # Special token ids (Gemma convention)
    pad_token_id: int = 0
    eos_token_id: int = 1
    bos_token_id: int = 2

    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.query_pre_attn_scalar is None:
            self.query_pre_attn_scalar = self.head_dim
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.gqa_impl not in ("native", "repeat"):
            raise ValueError("gqa_impl must be 'native' or 'repeat'")
        if self.global_every < 1:
            raise ValueError("global_every must be >= 1")

    # ------------------------------------------------------------------ helpers
    def is_global(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % self.global_every == 0

    @property
    def layer_types(self) -> list[str]:
        return [
            "full_attention" if self.is_global(i) else "sliding_attention"
            for i in range(self.n_layers)
        ]

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> GemmaConfig:
        return cls(**json.loads(Path(path).read_text()))

    @classmethod
    def from_preset(cls, name: str, **overrides) -> GemmaConfig:
        if name not in PRESETS:
            raise KeyError(f"Unknown preset {name!r}. Choose from {sorted(PRESETS)}")
        return cls(**{**PRESETS[name], **overrides})


PRESETS: dict[str, dict] = {
    # ~7.8M params: trains in minutes on a laptop CPU/MPS; good for learning.
    "tiny": dict(
        vocab_size=8192,
        d_model=256,
        n_layers=6,
        n_heads=4,
        n_kv_heads=1,
        head_dim=64,
        ffn_dim=1024,
        sliding_window=128,
        max_seq_len=512,
    ),
    # ~50M params: a single consumer GPU / Colab T4 in an hour or two.
    "small": dict(
        vocab_size=8192,
        d_model=512,
        n_layers=12,
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        ffn_dim=2048,
        sliding_window=256,
        max_seq_len=1024,
    ),
    # Shape of Google's released gemma-3-270m (for reference / weight loading).
    "gemma3-270m": dict(
        vocab_size=262_144,
        d_model=640,
        n_layers=18,
        n_heads=4,
        n_kv_heads=1,
        head_dim=256,
        ffn_dim=2048,
        sliding_window=512,
        max_seq_len=32_768,
    ),
}
