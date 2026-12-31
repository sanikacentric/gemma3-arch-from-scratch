"""Hugging Face model card generator.

Measured numbers (quality, speed, validation) are copied from the benchmark
results.json when one is passed; the card never contains estimates.
"""

from __future__ import annotations

from .model import Gemma3

GITHUB = "https://github.com/sanikacentric/gemma3-arch-from-scratch"
SPACE = "https://huggingface.co/spaces/saisanirose/g3scratch-demo"


def _results_section(res: dict | None) -> str:
    if not res:
        return ""
    ev, v = res["eval"], res["validation"]
    inf = {(x["kv_cache"], x["gqa_impl"]): x for x in res["inference"]}
    cached = inf[(True, "native")]
    hw = res["hardware"]
    hp, rd = v["hf_parity"], v["resume_determinism"]
    lines = [
        "## Measured results",
        "",
        f"Measured on a GitHub Actions `ubuntu-latest` runner ({hw.get('cpu', 'CPU')}, "
        f"{hw.get('logical_cpus')} vCPUs, PyTorch using {hw.get('torch_threads')} threads, no GPU). Raw data and method: "
        f"[BENCHMARKS.md]({GITHUB}/blob/main/docs/BENCHMARKS.md).",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Validation loss / perplexity (held-out TinyStories) | {ev['val']['loss']} / {ev['val']['perplexity']} |",
        f"| Training loss / perplexity | {ev['train']['loss']} / {ev['train']['perplexity']} |",
    ]
    if "training_duration_s" in res:
        lines.append(
            f"| Training time / tokens seen | {res['training_duration_s'] / 3600:.2f} h / {res['training_tokens']:,} |"
        )
    lines += [
        f"| Decode speed, batch 1, KV cache on (CPU) | {cached['decode_tok_per_s_median']:,.0f} tokens/s |",
        f"| Time to first token (CPU) | {cached['ttft_ms_median']:.1f} ms |",
        f"| Logit parity vs transformers `Gemma3ForCausalLM` | max abs diff {hp['max_abs_logit_diff']:.1e} |",
        f"| Greedy decoding identical to `transformers.generate()` | {'yes' if hp['greedy_tokens_identical'] else 'no'} ({hp['greedy_tokens_compared']} tokens) |",
        f"| Interrupted + resumed training is bit-identical | {'yes' if rd['passed'] else 'no'} |",
        "",
    ]
    if res.get("samples"):
        s = res["samples"][0]
        lines += [
            "## Sample (unedited)",
            "",
            f"Prompt `{s['prompt']}`, temperature {s['temperature']}, top-k {s['top_k']}, "
            f"top-p {s['top_p']}, seed {s['seed']}:",
            "",
            "> " + s["text"].replace("\n", "\n> "),
            "",
        ]
    return "\n".join(lines)


def render_model_card(
    model: Gemma3,
    repo_id: str | None = None,
    train_config: dict | None = None,
    results: dict | None = None,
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
language:
  - en
tags:
  - gemma3
  - from-scratch
  - educational
  - pytorch
  - tinystories
datasets:
  - roneneldan/TinyStories
---

# G3Scratch-7M — the Gemma 3 architecture, built from scratch

A {n / 1e6:.1f}M-parameter language model that reimplements Google DeepMind's **Gemma 3**
decoder architecture ([Gemma 3 Technical Report, arXiv:2503.19786](https://arxiv.org/abs/2503.19786))
from first principles in plain PyTorch, then trains it from random weights on TinyStories.

The weights are stored in the standard `Gemma3ForCausalLM` format (`model_type: gemma3_text`),
so they load with stock 🤗 Transformers. A test in the repository checks that the from-scratch
code and the Transformers implementation produce the same logits and the same greedy text.

- **Code, tests and benchmarks:** {GITHUB}
- **Try it:** {SPACE}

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

- Data: TinyStories (synthetic short children's stories; Eldan & Li, 2023, arXiv:2305.07759)
- Steps: {tc.get("max_steps", "n/a")} · batch {tc.get("batch_size", "n/a")} × sequence {tc.get("seq_len", "n/a")}
- Optimizer: AdamW, linear warm-up then cosine decay, peak LR {tc.get("lr", "n/a")}
- Compute: one free GitHub Actions CPU runner, no GPU

{_results_section(results)}
## Limitations

This is an educational model. It writes simple English children's stories and knows nothing
else; it is not instruction-tuned and must not be used for factual answers. With 7.8M parameters
it often loses track of characters and plot. It is an independent reimplementation of the
architecture, not affiliated with or endorsed by Google, and it uses no Google weights.

## Acknowledgements

Architecture: Gemma Team, Google DeepMind. Data: TinyStories (Eldan & Li). Built with AI
assistance (Anthropic's Claude) for code, tests and documentation; design review, training and
publishing by the author.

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
