# Gemma3 Arch From Scratch (G3Scratch)

[![CI](https://github.com/sanikacentric/gemma3-arch-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/sanikacentric/gemma3-arch-from-scratch/actions/workflows/ci.yml)
[![Model on HF](https://img.shields.io/badge/%F0%9F%A4%97%20model-saisanirose%2Fg3scratch--7m-yellow)](https://huggingface.co/saisanirose/g3scratch-7m)
[![Demo on HF Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20demo-g3scratch--demo-blue)](https://huggingface.co/spaces/saisanirose/g3scratch-demo)

An independent, from-scratch PyTorch implementation of the decoder architecture from Google
DeepMind's **Gemma 3** ([Gemma 3 Technical Report, arXiv:2503.19786](https://arxiv.org/abs/2503.19786)),
trained from random weights on TinyStories with free compute, verified against Hugging Face
`transformers`, and published in the standard `Gemma3ForCausalLM` format.

- **Model:** https://huggingface.co/saisanirose/g3scratch-7m
- **Interactive demo:** https://huggingface.co/spaces/saisanirose/g3scratch-demo
- **Measured benchmarks:** [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · **Validation report:** [docs/VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md) · **Raw data:** [benchmarks/results.json](benchmarks/results.json)

> The architecture is Google DeepMind's. This repository is an educational reimplementation, not
> affiliated with or endorsed by Google, and it uses no Google weights. The Hugging Face identifiers
> `Gemma3ForCausalLM` and `gemma3_text` are kept on purpose so the weights load in stock `transformers`.

## Results at a glance

Every number below was measured in one GitHub Actions job on a free `ubuntu-latest` runner
(AMD EPYC 7763, 4 vCPUs, PyTorch using 2 threads, no GPU). Nothing is estimated.

| | |
|---|---|
| Parameters | **7,805,952** (6 layers: 5 local sliding-window + 1 global) |
| Data | TinyStories: 199,955 stories, 44.1M training tokens, 415K held-out validation tokens |
| Training | 3,000 steps × 32 × 256 = 24.6M tokens in **3h 06m** wall-clock on CPU, 2,196 tokens/s, peak 3.9 GB RAM |
| Quality | validation loss **2.033**, perplexity **7.64** (training loss 1.888, perplexity 6.61) |
| Inference (CPU, batch 1) | **194 tokens/s** with the KV cache, **7.8 ms** to the first token |
| KV cache | **3.87×** faster decoding than recomputing the sequence |
| Native GQA vs explicit K/V copies | **1.08×** faster with the cache; no difference without it |
| Hugging Face parity | max logit difference **1.05e-5**; 110 greedy tokens identical to `transformers.generate()` |
| Crash recovery | interrupted + resumed training is **bit-identical** to an uninterrupted run |
| Tests | **23 passed**, ruff lint and format clean |

![Training curve](docs/img/training_curve.png)

![Inference benchmarks](docs/img/inference.png)

## Generated samples (unedited)

From the trained checkpoint, temperature 0.8, top-k 50, top-p 0.95. All five are in
[benchmarks/samples.md](benchmarks/samples.md).

> **Once upon a time**, there was a little boy named Timmy. Timmy loved to play with his toys and run around outside. One day, Timmy's mom asked him to help her with the laundry. Timmy was so excited to help his mom.
>
> They went to the bathroom and found a small bottle. Timmy held it up and showed his mom the bottle. His mom smiled and said, "Wow, Timmy! You did a great job, Timmy!" Timmy felt proud of himself for helping his mom and using the bottle. He was glad that his mom had helped him.

> **One day, a big storm came to the forest.** The sun was very hot and the ground was starting to shake. The people inside were scared of the storm.
>
> Then, a kind boy came to the forest. He saw the storm and wanted to help. He quickly ran to the window and tried to get the hose out. He struggled and tried to push the door open. The door opened and out came a family of children.

The grammar is fluent; the logic is not (the storm is "very hot", and the laundry errand ends in the
bathroom with a bottle). That is what 7.8M parameters and 24.6M training tokens buy.

## End-to-end workflow

```
TinyStories (Hugging Face)
   │  g3scratch prepare-data      train an 8,192-token byte-level BPE, tokenize to uint16 files
   ▼
data/  tokenizer.json · train.bin · val.bin · meta.json
   │  g3scratch train --stop-at 1500   session 1 (saves last/ at the stop step)
   │  g3scratch train --resume         session 2 (optimizer, RNG and best-loss state restored)
   ▼
runs/tiny/  best/ · last/ · metrics.jsonl · train_sessions.jsonl
   │  g3scratch benchmark          quality, speed, memory, KV cache, GQA, parity, recovery, samples
   ▼
benchmarks/  results.json · samples.md        → scripts/make_charts.py, scripts/make_report.py
   │  g3scratch export-hf --results benchmarks/results.json
   ▼
hf_export/  Gemma3ForCausalLM weights · config · tokenizer · model card with measured results
   │  upload (web UI or g3scratch push)
   ▼
huggingface.co/saisanirose/g3scratch-7m  ──►  Space: saisanirose/g3scratch-demo (ZeroGPU)
```

The whole pipeline runs in GitHub Actions for free on a public repository: **Actions → Train and
benchmark on TinyStories → Run workflow** ([.github/workflows/train.yml](.github/workflows/train.yml)).

## Architecture

![Architecture](docs/architecture.png)

| Gemma 3 feature | Where in the code |
|---|---|
| 5 local sliding-window layers : 1 global layer | `GemmaConfig.is_global`, `Attention.window` |
| Two RoPE bases (10k local, 1M global) | `RotaryEmbedding`, `Gemma3.forward` |
| QK-norm (replaces Gemma 2 soft-capping) | `Attention.q_norm / k_norm` |
| Sandwich norms (pre + post, around attention and MLP) | `DecoderLayer` |
| `(1 + w)` RMSNorm, zero-initialised, float32 maths | `RMSNorm` |
| GeGLU feed-forward (tanh GELU) | `GeGLU` |
| √d-scaled embeddings, tied output head | `Gemma3.embed_scale`, `lm_head_weight` |
| Grouped-query attention without K/V copies (`enable_gqa`), decoupled `head_dim` | `Attention` |
| KV cache that keeps only the window for local layers | `LayerCache.update` |

Where the parameters are:

![Parameter distribution](docs/img/parameters.png)

The full walkthrough, including how Gemma 3 differs from Mistral 7B, is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Training configuration (`configs/tiny.yaml`)

| Setting | Value |
|---|---|
| Model | d_model 256 · 6 layers · 4 query heads / 1 KV head · head_dim 64 · FFN 1,024 · window 128 · context 512 |
| Batch | 32 sequences × 256 tokens, no gradient accumulation |
| Steps | 3,000 (24,576,000 tokens) |
| Optimizer | AdamW, β (0.9, 0.95), weight decay 0.1 on matrices only, gradient clip 1.0 |
| Learning rate | 100 warm-up steps to 3e-3, cosine decay to 3e-4 |
| Evaluation | every 250 steps, best checkpoint kept by validation loss |
| Precision | float32 on CPU (bf16 autocast is used automatically on CUDA) |

## Engineering validation

| Check | Result |
|---|---|
| Logits match `transformers` 5.27.1 `Gemma3ForCausalLM` | PASS, max difference 1.05e-5 over 4 × 256 tokens |
| Greedy decoding matches `transformers.generate()` | PASS, 110 tokens identical |
| Native GQA (`enable_gqa`) equals explicit K/V copies | PASS, difference 0.0 |
| Every checkpoint contains its tokenizer | PASS, `best/` and `last/` match the dataset tokenizer |
| Deterministic recovery (7.8M model, real data, stop at 20 of 40 steps) | PASS, bit-identical weights and loss curve |
| Production run stopped at step 1,500 and resumed | PASS |

Two defects were found and fixed during validation, each with a regression test; see
[docs/VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md).

## Quick start

```bash
git clone https://github.com/sanikacentric/gemma3-arch-from-scratch && cd gemma3-arch-from-scratch
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data]"
pytest -q                                   # 23 passed

g3scratch info --preset tiny                # 7,805,952 params, layer pattern L L L L L G
g3scratch prepare-data --out data --max-docs 200000
g3scratch train --config configs/tiny.yaml  # add --stop-at N, then --resume, to split it up
g3scratch generate --checkpoint runs/tiny/best --prompt "Once upon a time"
g3scratch benchmark --checkpoint runs/tiny/best --data-dir data --out benchmarks
```

Use the published model without this repository:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("saisanirose/g3scratch-7m")
model = AutoModelForCausalLM.from_pretrained("saisanirose/g3scratch-7m")
ids = tok("Once upon a time", return_tensors="pt").input_ids
print(tok.decode(model.generate(ids, max_new_tokens=120, do_sample=True, temperature=0.8, top_k=50)[0],
                 skip_special_tokens=True))
```

## Hardware requirements

| Task | What was measured | Guidance |
|---|---|---|
| Training the 7.8M model | 3h 06m on 2 threads of an AMD EPYC 7763 (free GitHub runner), peak 3.9 GB RAM | any machine with 8 GB RAM; more CPU cores or a GPU shortens it |
| Inference | 194 tokens/s on CPU, 743 MB process memory (mostly Python + PyTorch) | any laptop; no GPU needed |
| Tests | 23 tests in about 11 s | any machine |
| Demo Space | runs on free ZeroGPU (generation inside `@spaces.GPU`); also runs unchanged on CPU | free account |

Presets: `tiny` (7.8M, the published model), `small` (50M, sized for one GPU), and `gemma3-270m`
(the shape of Google's released 270M model, for loading its weights through `g3scratch.hf_export.from_hf`).

## Known limitations

- **Small model, narrow data.** It writes simple children's stories and nothing else. It often loses
  track of characters and plot, and it is not instruction-tuned. Do not use it for facts.
- **Validation split.** The held-out set is the first 1% of the 199,955 downloaded training stories,
  not TinyStories' official validation split.
- **CPU-only training.** PyTorch used 2 of the runner's 4 vCPUs (one thread per physical core), so
  training speed reflects 2 threads.
- **Memory measurement.** Process RSS is dominated by Python and PyTorch at this size, so it cannot
  separate inference settings. The KV cache itself is only about 422 KB (computed from the config).
- **Hardware coverage.** Benchmarks cover one CPU type. GPU performance, including on ZeroGPU, was not
  benchmarked.
- **Independent reimplementation.** Matches the `transformers` Gemma 3 text decoder numerically; the
  multimodal parts of Gemma 3 (vision encoder) are not implemented.

## Reproduce everything

1. Fork or clone this repository (keep it public for free Actions minutes).
2. **Actions → Train and benchmark on TinyStories → Run workflow** (defaults: 200,000 stories, stop at step 1,500).
3. Download the `training-run` and `hf-export` artifacts from the run page.
4. `python scripts/make_charts.py benchmarks/results.json docs/img` and
   `python scripts/make_report.py benchmarks/results.json docs benchmarks/logs` rebuild the charts and reports.

Training is deterministic on a given machine and software stack; the recovery check above verifies this bit for bit.

## Project layout

```
src/g3scratch/
  config.py      GemmaConfig + presets
  model.py       the Gemma 3 decoder (start reading here)
  generate.py    sampling with KV cache (and a no-cache path for benchmarking)
  tokenizer.py   byte-level BPE trained from scratch
  data.py        dataset -> uint16 token files, random-window batches
  train.py       training loop, checkpoints, exact resume, session records
  bench.py       benchmarks and validation checks
  hf_export.py   convert to/from transformers Gemma3ForCausalLM, push to Hub
  card.py        model card (fills in measured results)
  cli.py         the `g3scratch` command
tests/           23 unit, parity, resume and end-to-end tests
configs/         tiny.yaml (published model), small.yaml
benchmarks/      measured results, samples, training metrics and CI logs
scripts/         chart and report generators
space/           Gradio demo for Hugging Face Spaces (ZeroGPU)
docs/            architecture, benchmarks, validation report, diagram
```

## AI-assisted development

This project was built with AI assistance (Anthropic's Claude), used for code generation, tests and
documentation. Architecture choices, review, training runs and publishing are mine.

## Acknowledgements and license

Architecture: *Gemma 3 Technical Report*, Gemma Team, Google DeepMind (2025), arXiv:2503.19786.
Data: *TinyStories*, Eldan & Li (2023), arXiv:2305.07759.

License: Apache-2.0
