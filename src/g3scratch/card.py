"""Hugging Face model card generator."""

from __future__ import annotations

from .model import Gemma3

GITHUB = "https://github.com/sanikacentric/gemma3-arch-from-scratch"


def render_model_card(
    model: Gemma3, repo_id: str | None = None, train_config: dict | None = None
) -> str:
    c = model.cfg
    repo_id = repo_id or "saisanirose/g3scratch-7m"
    n = model.num_params()
    tc = train_config or {}
    n_global = sum(t == "full_attention" for t in c.layer_types)
    return f"""---
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
tags:
  - gemma3
  - from-scratch
  - educational
  - pytorch
datasets:
  - roneneldan/TinyStories
---

# G3Scratch — Gemma 3, built from scratch

A {n / 1e6:.1f}M-parameter language model that reimplements the **Gemma 3** decoder
architecture (Gemma Team, Google DeepMind, 2025, [arXiv:2503.19786](https://arxiv.org/abs/2503.19786))
from first principles in plain PyTorch, then trained from random weights.

The weights are saved in the standard `Gemma3ForCausalLM` format, so they load with
stock 🤗 Transformers. The implementation's outputs match the reference
`transformers` Gemma 3 code to within float32 rounding (see the parity test in the repo).

**Code:** {GITHUB}

## Quick start

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("{repo_id}")
model = AutoModelForCausalLM.from_pretrained("{repo_id}")

ids = tok("Once upon a time", return_tensors="pt").input_ids
out = model.generate(ids, max_new_tokens=120, do_sample=True, temperature=0.8, top_k=50)
print(tok.decode(out[0], skip_special_tokens=True))
```

## Architecture

| | Value |
|---|---|
| Parameters | {n:,} |
| Layers | {c.n_layers} ({c.n_layers - n_global} local sliding-window, {n_global} global) |
| Hidden size / FFN (GeGLU) | {c.d_model} / {c.ffn_dim} |
| Attention heads / KV heads / head dim | {c.n_heads} / {c.n_kv_heads} / {c.head_dim} |
| Sliding window | {c.sliding_window} tokens |
| RoPE base (local / global) | {c.rope_local_base:,.0f} / {c.rope_global_base:,.0f} |
| Context length | {c.max_seq_len} |
| Vocabulary | {c.vocab_size} (byte-level BPE trained from scratch) |

Gemma 3 features implemented: 5:1 interleaved local/global attention, dual RoPE
frequencies, QK-norm, sandwich (pre + post) RMSNorm, zero-initialised `(1 + w)` RMSNorm,
GeGLU feed-forward, √d-scaled tied embeddings, grouped-query attention, and a
sliding-window-aware KV cache.

## Training

- Data: TinyStories (synthetic short children's stories)
- Steps: {tc.get("max_steps", "n/a")} · batch {tc.get("batch_size", "n/a")} × seq {tc.get("seq_len", "n/a")}
- Optimizer: AdamW, warmup + cosine decay, peak LR {tc.get("lr", "n/a")}

## Limitations

This is an educational model. It writes simple English stories and knows nothing
else; it is not instruction-tuned and should not be used for factual answers.
It is an independent reimplementation, not affiliated with or endorsed by Google,
and it uses no Google weights.

## Citation

```bibtex
@article{{gemma3_2025,
  title  = {{Gemma 3 Technical Report}},
  author = {{Gemma Team, Google DeepMind}},
  journal= {{arXiv preprint arXiv:2503.19786}},
  year   = {{2025}}
}}
```
"""
