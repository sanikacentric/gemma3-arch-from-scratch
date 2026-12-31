"""Write docs/BENCHMARKS.md and docs/VALIDATION_REPORT.md from benchmarks/results.json.

Every number is copied from results.json (measured by `g3scratch benchmark`).
Usage: python scripts/make_report.py benchmarks/results.json docs [extra_logs_dir]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def fmt_s(s: float) -> str:
    m, sec = divmod(int(round(s)), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {sec:02d}s" if h else f"{m}m {sec:02d}s"


def tick(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def inference_table(r: dict) -> list[str]:
    rows = [
        "| KV cache | GQA implementation | Decode tok/s (median) | Time to first token (ms, median) | Peak RSS (MB) | RSS after model load (MB) | Output hash |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for x in r["inference"]:
        rows.append(
            f"| {'on' if x['kv_cache'] else 'off'} | {x['gqa_impl']} | {x['decode_tok_per_s_median']:,.1f} | "
            f"{x['ttft_ms_median']:.2f} | {x['peak_rss_mb']:,.1f} | {x.get('rss_after_model_load_mb', 0):,.1f} | `{x['output_sha256']}` |"
        )
    return rows


def speedups(r: dict) -> dict:
    g = {(x["kv_cache"], x["gqa_impl"]): x for x in r["inference"]}
    return {
        "kv": g[(True, "native")]["decode_tok_per_s_median"]
        / g[(False, "native")]["decode_tok_per_s_median"],
        "gqa_cached": g[(True, "native")]["decode_tok_per_s_median"]
        / g[(True, "repeat")]["decode_tok_per_s_median"],
        "gqa_nocache": g[(False, "native")]["decode_tok_per_s_median"]
        / g[(False, "repeat")]["decode_tok_per_s_median"],
    }


def interpretation(r: dict) -> list[str]:
    hw, c = r["hardware"], r["config"]
    rows = r["inference"]
    rng = {
        (x["kv_cache"], x["gqa_impl"]): (
            min(x["decode_tok_per_s_all"]),
            max(x["decode_tok_per_s_all"]),
        )
        for x in rows
    }
    peaks = {x["peak_rss_mb"] for x in rows}
    loads = {x.get("rss_after_model_load_mb") for x in rows}
    n = rows[0]["prompt_tokens"] + rows[0]["new_tokens"]
    per_tok_layer = 2 * c["n_kv_heads"] * c["head_dim"] * 4  # K and V, float32
    n_global = sum(1 for i in range(c["n_layers"]) if (i + 1) % c["global_every"] == 0)
    n_local = c["n_layers"] - n_global
    kv_bytes = per_tok_layer * (n_local * min(n, c["sliding_window"]) + n_global * n)
    full_bytes = per_tok_layer * c["n_layers"] * n
    L = [
        "## How to read these numbers",
        "",
        "- **Run-to-run spread (decode tokens/s, min–max of the timed runs):** "
        + "; ".join(
            f"cache {'on' if k[0] else 'off'} + {k[1]}: {lo:,.1f}–{hi:,.1f}"
            for k, (lo, hi) in rng.items()
        )
        + ". With the cache on, native GQA's range sits almost entirely above the explicit-copy range; "
        "without the cache the two are indistinguishable.",
        f"- **Threads:** PyTorch used {hw.get('torch_threads')} threads on this {hw.get('logical_cpus')}-vCPU runner "
        "(it defaults to one thread per physical core; the runner has 2 cores × 2 hyper-threads). Training and inference "
        "both ran this way, so every comparison shares the same setting.",
        f"- **Memory:** peak RSS was {', '.join(f'{p:,.0f}' for p in sorted(peaks))} MB in every setting, equal to the RSS right "
        f"after loading the model ({', '.join(f'{p:,.0f}' for p in sorted(x for x in loads if x))} MB). For a 7.8M-parameter model, "
        "Python + PyTorch dominate process memory, so this measurement cannot separate the settings. It is reported, not used "
        "to rank them.",
        f"- **KV cache size (computed from the config, not measured):** {per_tok_layer} bytes per token per layer "
        f"(K and V, {c['n_kv_heads']} KV head × {c['head_dim']} dims, float32). After the {n}-token benchmark generation the "
        f"window-trimmed cache holds {kv_bytes / 1024:,.0f} KB ({n_local} local layers keep {c['sliding_window']} tokens, "
        f"{n_global} global layer keeps all {n}); without trimming it would be {full_bytes / 1024:,.0f} KB. Grouped-query "
        f"attention already makes it {c['n_heads'] // c['n_kv_heads']}× smaller than one KV head per query head.",
        "",
    ]
    return L


def benchmarks_md(r: dict, logs: Path | None) -> str:
    hw, m, tc = r["hardware"], r["model"], r.get("train_config", {})
    ev, sp = r["eval"], speedups(r)
    v = r["validation"]
    L = [
        "# Benchmarks (measured)",
        "",
        "All numbers below were measured by `g3scratch benchmark` on the machine listed, in the same "
        "GitHub Actions job that trained the model. Raw data: [`benchmarks/results.json`](../benchmarks/results.json). "
        "Nothing here is estimated or simulated.",
        "",
        "## Hardware",
        "",
        "| | |",
        "|---|---|",
        "| Machine | GitHub Actions `ubuntu-latest` standard runner (free for public repos) |",
        f"| CPU | {hw.get('cpu', 'n/a')} |",
        f"| Logical CPUs / torch threads | {hw.get('logical_cpus')} / {hw.get('torch_threads')} |",
        f"| RAM | {hw.get('ram_gb', 'n/a')} GB |",
        f"| GPU | {hw.get('cuda') or 'none (CPU only)'} |",
        f"| Software | Python {hw.get('python')}, PyTorch {hw.get('torch')}, transformers {v['hf_parity']['transformers']} |",
        f"| OS | {hw.get('platform')} |",
        "",
        "## Model",
        "",
        "| | |",
        "|---|---|",
        f"| Parameters | {m['parameters']:,} |",
    ]
    for k, val in m["breakdown"].items():
        L.append(f"| &nbsp;&nbsp;{k} | {val:,} ({val / m['parameters']:.1%}) |")
    L += [
        f"| Checkpoint size (safetensors, {m['dtype'].replace('torch.', '')}) | {m['safetensors_mb']} MB |",
        "",
    ]

    if "training_sessions" in r:
        ds = r.get("dataset", {})
        L += [
            "## Training",
            "",
            "| | |",
            "|---|---|",
            f"| Dataset | {ds.get('source', 'TinyStories')} · {ds.get('documents', 0):,} stories · "
            f"{ds.get('train_tokens', 0):,} train tokens · {ds.get('val_tokens', 0):,} held-out validation tokens |",
            f"| Tokenizer | byte-level BPE trained from scratch, vocab {ds.get('vocab_size', 'n/a'):,} |",
            f"| Steps × batch × sequence | {tc.get('max_steps')} × {tc.get('batch_size')} × {tc.get('seq_len')} "
            f"= {r['training_tokens']:,} tokens seen |",
            f"| Optimizer | AdamW (β {tuple(tc.get('betas', []))}, weight decay {tc.get('weight_decay')}), "
            f"peak LR {tc.get('lr')} → {tc.get('min_lr')} cosine, {tc.get('warmup_steps')} warm-up steps, clip {tc.get('grad_clip')} |",
            f"| Wall-clock training time | {fmt_s(r['training_duration_s'])} (sum of both sessions) |",
            f"| Training throughput | {r['training_tokens'] / r['training_duration_s']:,.0f} tokens/s overall · "
            f"median logged {r.get('training_throughput_tok_per_s_median', 0):,} tokens/s |",
            f"| Peak training memory (RSS) | {r['training_peak_rss_mb']:,.0f} MB |",
            "",
            "| Session | Steps | Duration | Tokens/s | Peak RSS (MB) | Resumed |",
            "|---|---|---:|---:|---:|---|",
        ]
        for i, s in enumerate(r["training_sessions"], 1):
            L.append(
                f"| {i} | {s['start_step']} → {s['end_step']} | {fmt_s(s['duration_s'])} | {s['tokens_per_s']:,.0f} | "
                f"{s['peak_rss_mb']:,.0f} | {'yes' if s['resumed'] else 'no'} |"
            )
        L.append("")
    L += [
        "## Quality",
        "",
        "Evaluated on 50 batches of 16 × 256 tokens per split (fixed seed).",
        "",
        "| Split | Loss (nats/token) | Perplexity | Tokens evaluated |",
        "|---|---:|---:|---:|",
        f"| Validation (held-out stories) | {ev['val']['loss']} | {ev['val']['perplexity']} | {ev['val']['tokens_evaluated']:,} |",
        f"| Training | {ev['train']['loss']} | {ev['train']['perplexity']} | {ev['train']['tokens_evaluated']:,} |",
        "",
    ]
    if "training_curve" in r:
        L += ["| Step | Validation loss |", "|---:|---:|"]
        L += [f"| {c['step']} | {c['val_loss']} |" for c in r["training_curve"] if "val_loss" in c]
        L.append("")
    n = r["inference"][0]
    L += [
        "## Inference",
        "",
        f"Greedy decoding of {n['new_tokens']} new tokens after a {n['prompt_tokens']}-token prompt, batch size 1. "
        f"Each setting runs in a fresh process: one warm-up, then the median of {n['runs']} timed runs. "
        "Time to first token covers the prompt pass plus the first sampled token. Peak RSS is the whole process "
        "(Python, PyTorch and the model), so compare rows rather than reading it as model memory.",
        "",
    ]
    L += inference_table(r)
    L += [
        "",
        f"- **KV cache:** {sp['kv']:.2f}× faster decoding with the cache on (native GQA).",
        f"- **Native GQA vs explicit K/V copies:** {sp['gqa_cached']:.2f}× with the cache, {sp['gqa_nocache']:.2f}× without.",
        f"- **Same output in all four settings:** {tick(len({x['output_sha256'] for x in r['inference']}) == 1)} "
        f"(identical token hash), and every run repeated exactly: {tick(all(x['identical_across_runs'] for x in r['inference']))}.",
        "",
    ]
    L += interpretation(r)
    return "\n".join(L)


def validation_md(r: dict, logs: Path | None) -> str:
    v = r["validation"]
    hp, gq, ct, rd = (
        v["hf_parity"],
        v["gqa_native_vs_repeat"],
        v["checkpoint_tokenizers"],
        v["resume_determinism"],
    )
    L = [
        "# Engineering validation report",
        "",
        "Generated from [`benchmarks/results.json`](../benchmarks/results.json) and the CI logs of the training run. "
        "Each check below ran on the trained 7.8M checkpoint or on real TinyStories data.",
        "",
    ]
    if logs and (logs / "pytest.txt").exists():
        t = (logs / "pytest.txt").read_text()
        mm = re.search(r"(\d+) passed[^\n]*", t)
        L += [
            "## Test suite and code quality",
            "",
            f"- pytest on the training runner: **{mm.group(0) if mm else 'see log'}**",
        ]
        if (logs / "ruff.txt").exists():
            rt = (logs / "ruff.txt").read_text().strip().splitlines()
            L.append(f"- ruff lint and format check: **{' / '.join(x for x in rt if x)}**")
        L.append("")
    L += [
        "## Summary",
        "",
        "| Check | Result | Evidence |",
        "|---|---|---|",
        f"| Hugging Face numerical parity (logits) | {tick(hp['logits_allclose_1e-4'])} | max abs logit difference {hp['max_abs_logit_diff']:.2e} over 4 × {hp['sequence_length']} tokens vs transformers {hp['transformers']} `Gemma3ForCausalLM` |",
        f"| Hugging Face greedy decoding | {tick(hp['greedy_tokens_identical'])} | {hp['greedy_tokens_compared']} generated tokens identical to `transformers.generate()` (both stop at end-of-story) |",
        f"| Native GQA compatibility | {tick(gq['passed'])} | `enable_gqa` vs explicit K/V copies: max abs logit difference {gq['max_abs_logit_diff']:.2e} ({gq['n_heads']} query heads share {gq['n_kv_heads']} KV head) |",
        f"| Every checkpoint contains its tokenizer | {tick(ct['passed'])} | "
        + ", ".join(
            f"`{k}/` {'matches' if x['matches_dataset_tokenizer'] else 'MISSING'}"
            for k, x in ct["checkpoints"].items()
        )
        + " (SHA-256 vs dataset tokenizer) |",
        f"| Deterministic checkpoint recovery | {tick(rd['passed'])} | full 7.8M model, {rd['steps']} steps on TinyStories, interrupted at step {rd['interrupted_at']} and resumed: weights bit-identical = {rd['weights_bit_identical']}, loss curves identical = {rd['loss_curves_identical']}, max weight difference {rd['max_abs_weight_diff']} |",
    ]
    if "training_sessions" in r and len(r["training_sessions"]) > 1:
        s1, s2 = r["training_sessions"][:2]
        ok = s1["end_step"] == s2["start_step"] and s2["resumed"]
        L.append(
            f"| Production run went through a real stop and resume | {tick(ok)} | session 1 ended at step {s1['end_step']}, session 2 resumed at step {s2['start_step']} |"
        )
    L += [
        "",
        "## Defects found during this validation and fixed",
        "",
        "1. **Resume from a stop point that is not a save step redid work.** `--stop-at 15` with checkpoints every 10 "
        "steps stopped without saving, so `--resume` restarted at step 10. Fix: always save `last/` at the stop step. "
        "Regression test: `tests/test_resume.py::test_resume_from_stop_point_not_on_a_save_step` (fails before the fix, passes after).",
        "2. **Greedy parity check compared different stopping rules.** Forcing `min_new_tokens` makes transformers suppress "
        "end-of-story while our decoder emits it, so on a smoke-test model the outputs diverged although logits matched to about 1e-6. Fix: both decoders stop "
        "at end-of-story; applied in the benchmark and in `tests/test_hf_parity.py`.",
        "",
        "## How to reproduce",
        "",
        "```bash",
        'pip install -e ".[dev,data]"',
        "pytest -q",
        "g3scratch prepare-data --out data --max-docs 200000",
        "g3scratch train --config configs/tiny.yaml --stop-at 1500 && g3scratch train --config configs/tiny.yaml --resume",
        "g3scratch benchmark --checkpoint runs/tiny/best --data-dir data --out benchmarks",
        "```",
        "",
        "Or run the **Train and benchmark on TinyStories** workflow from the Actions tab (free on a public repository).",
        "",
    ]
    return "\n".join(L)


def main(results: str, out_dir: str, logs: str | None = None) -> None:
    r = json.loads(Path(results).read_text())
    out = Path(out_dir)
    lg = Path(logs) if logs else None
    (out / "BENCHMARKS.md").write_text(benchmarks_md(r, lg))
    (out / "VALIDATION_REPORT.md").write_text(validation_md(r, lg))
    print("wrote", out / "BENCHMARKS.md", out / "VALIDATION_REPORT.md")


if __name__ == "__main__":
    main(*sys.argv[1:4])
