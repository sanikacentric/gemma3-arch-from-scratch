# G3Scratch: Gemma 3, built from scratch

[![CI](https://github.com/sanikacentric/gemma3-arch-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/sanikacentric/gemma3-arch-from-scratch/actions)
[![Model on HF](https://img.shields.io/badge/%F0%9F%A4%97-saisanirose%2Fg3scratch--7m-yellow)](https://huggingface.co/saisanirose/g3scratch-7m)

A from-scratch PyTorch implementation of Google DeepMind's **Gemma 3** decoder
([Gemma 3 Technical Report, arXiv:2503.19786](https://arxiv.org/abs/2503.19786)), trained
from random weights and published to Hugging Face in the standard `Gemma3ForCausalLM`
format.

The model is ~250 lines of readable PyTorch, and a test proves it is *correct*: its logits match
Hugging Face's reference Gemma 3 implementation to within 1e-4, and its greedy decoding
produces exactly the same tokens.

```
Prompt:  Once upon a time
Model:   (your sample here after training)
```

## What's inside

| Gemma 3 feature | Where |
|---|---|
| 5 local sliding-window layers : 1 global layer | `model.py` → `Attention.window`, `GemmaConfig.is_global` |
| Two RoPE bases (10k local, 1M global) | `RotaryEmbedding`, `Gemma3.forward` |
| QK-norm (replaces Gemma 2 soft-capping) | `Attention.q_norm / k_norm` |
| Sandwich norms (pre + post, around attention and MLP) | `DecoderLayer` |
| `(1 + w)` RMSNorm, zero-initialised | `RMSNorm` |
| GeGLU feed-forward (tanh GELU) | `GeGLU` |
| √d-scaled embeddings, tied output head | `Gemma3.embed_scale`, `lm_head_weight` |
| Grouped-query attention (no K/V copies, via `enable_gqa`), decoupled `head_dim` | `Attention` |
| KV cache that keeps only the window for local layers | `LayerCache.update` |

Full walkthrough, including how Gemma 3 differs from Mistral 7B: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Production features

- Installable package with a `g3scratch` CLI (`info`, `prepare-data`, `train`, `generate`, `export-hf`, `push`)
- YAML training configs; AdamW with warmup + cosine decay, gradient accumulation, clipping, bf16 autocast, optional `torch.compile`
- Checkpoints in `safetensors`; resuming restores optimizer, RNG and best-loss state, so an interrupted run ends bit-for-bit identical to an uninterrupted one; every checkpoint folder includes its tokenizer; JSONL metrics
- Byte-level BPE tokenizer trained from scratch, saved as `tokenizer.json`
- Export to 🤗 Transformers so anyone can `AutoModelForCausalLM.from_pretrained(...)`, plus an auto-generated model card
- Weight import *from* Transformers (e.g. load `google/gemma-3-270m` into this code)
- 19 tests: causality, sliding-window receptive field, KV-cache equivalence, overfitting, HF parity, end-to-end pipeline, and exact resume after interruption
- GitHub Actions CI (ruff + pytest on Python 3.10 / 3.12) and a Gradio demo Space

## Quick start

```bash
git clone https://github.com/sanikacentric/gemma3-arch-from-scratch && cd gemma3-arch-from-scratch
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data]"
pytest -q                          # 19 passed

g3scratch info --preset tiny       # 7.8M params, layer pattern L L L L L G
g3scratch prepare-data --out data  # downloads TinyStories, trains an 8k BPE tokenizer
g3scratch train --config configs/tiny.yaml
g3scratch generate --checkpoint runs/tiny/best --prompt "Once upon a time"
```

Presets: `tiny` (7.8M, laptop CPU / Apple Silicon), `small` (50M, one GPU or a Colab T4),
`gemma3-270m` (the shape of Google's released 270M model).

Training on a Mac: `--device mps` is picked automatically. Interrupted runs continue with `--resume`.

## Publish to Hugging Face

The model is published under the Hugging Face account `saisanirose`.

```bash
huggingface-cli login
g3scratch export-hf --checkpoint runs/tiny/best --out hf_export --repo-id saisanirose/g3scratch-7m
g3scratch push --folder hf_export --repo-id saisanirose/g3scratch-7m
```

Then anyone can run it with stock Transformers:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("saisanirose/g3scratch-7m")
model = AutoModelForCausalLM.from_pretrained("saisanirose/g3scratch-7m")
```

**Demo Space:** create a Gradio Space on the free *CPU Basic* hardware and upload the three files in `space/`.

## Project layout

```
src/g3scratch/
  config.py      GemmaConfig + presets
  model.py       the Gemma 3 decoder (start reading here)
  generate.py    sampling (temperature / top-k / top-p) with KV cache
  tokenizer.py   byte-level BPE trained from scratch
  data.py        dataset -> uint16 token files, random-window batches
  train.py       training loop and checkpoints
  hf_export.py   convert to/from transformers Gemma3ForCausalLM, push to Hub
  card.py        model card template
  cli.py         `g3scratch` command
tests/           unit, parity and end-to-end tests
configs/         tiny.yaml, small.yaml
space/           Gradio demo for Hugging Face Spaces
```

## Acknowledgements

Architecture from the *Gemma 3 Technical Report* (Gemma Team, Google DeepMind, 2025,
arXiv:2503.19786). Data: *TinyStories* (Eldan & Li, 2023, arXiv:2305.07759).
This is an independent educational reimplementation. It is not affiliated with Google and uses no Google weights.

## AI-assisted development

This project was built with AI assistance (Anthropic's Claude), used for code generation,
tests and documentation. Architecture choices, review, training runs and publishing are mine.

License: Apache-2.0
