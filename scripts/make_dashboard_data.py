"""Turn benchmarks/results.json into the JSON files behind the benchmark dashboard.

Each output is {"rows": [...], "meta": [...]}; meta carries this script's own text and its input,
so every number on the dashboard can be traced back to the measured results.
Usage: python scripts/make_dashboard_data.py benchmarks/results.json OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CODE = Path(__file__).read_text()


def write(out: Path, name: str, rows: list[dict]) -> None:
    meta = [
        {"label": "make_dashboard_data.py", "value": CODE, "type": "code", "lang": "python"},
        {
            "label": "Input",
            "value": "benchmarks/results.json (github.com/sanikacentric/gemma3-arch-from-scratch)",
        },
    ]
    (out / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, indent=1))


def main(results: str, out_dir: str) -> None:
    r = json.loads(Path(results).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    write(
        out,
        "training_curve",
        [
            {"step": c["step"], "train_loss": c["loss"], "val_loss": c.get("val_loss")}
            for c in r["training_curve"]
        ],
    )
    write(
        out,
        "sessions",
        [
            {
                "session": i,
                "start_step": s["start_step"],
                "end_step": s["end_step"],
                "duration_min": round(s["duration_s"] / 60, 1),
                "tokens": s["tokens"],
                "tokens_per_s": s["tokens_per_s"],
                "peak_rss_mb": s["peak_rss_mb"],
                "resumed": "yes" if s["resumed"] else "no",
            }
            for i, s in enumerate(r["training_sessions"], 1)
        ],
    )
    write(
        out,
        "quality",
        [
            {
                "split": name,
                "loss": r["eval"][key]["loss"],
                "perplexity": r["eval"][key]["perplexity"],
                "tokens_evaluated": r["eval"][key]["tokens_evaluated"],
            }
            for key, name in (("val", "validation"), ("train", "training"))
        ],
    )
    write(
        out,
        "inference",
        [
            {
                "setting": f"cache {'on' if x['kv_cache'] else 'off'} · {x['gqa_impl']}",
                "kv_cache": "on" if x["kv_cache"] else "off",
                "gqa": "native GQA" if x["gqa_impl"] == "native" else "explicit K/V copies",
                "decode_tok_per_s": x["decode_tok_per_s_median"],
                "decode_min": min(x["decode_tok_per_s_all"]),
                "decode_max": max(x["decode_tok_per_s_all"]),
                "ttft_ms": x["ttft_ms_median"],
                "peak_rss_mb": x["peak_rss_mb"],
                "runs": x["runs"],
                "new_tokens": x["new_tokens"],
            }
            for x in r["inference"]
        ],
    )
    v = r["validation"]
    hp, gq, ct, rd = (
        v["hf_parity"],
        v["gqa_native_vs_repeat"],
        v["checkpoint_tokenizers"],
        v["resume_determinism"],
    )
    write(
        out,
        "validation",
        [
            {
                "check": "Logits match transformers Gemma3ForCausalLM",
                "result": "PASS" if hp["logits_allclose_1e-4"] else "FAIL",
                "measured": hp["max_abs_logit_diff"],
                "unit": "max abs logit difference",
            },
            {
                "check": "Greedy text matches transformers.generate()",
                "result": "PASS" if hp["greedy_tokens_identical"] else "FAIL",
                "measured": hp["greedy_tokens_compared"],
                "unit": "identical tokens",
            },
            {
                "check": "Native GQA equals explicit K/V copies",
                "result": "PASS" if gq["passed"] else "FAIL",
                "measured": gq["max_abs_logit_diff"],
                "unit": "max abs logit difference",
            },
            {
                "check": "Every checkpoint has its tokenizer",
                "result": "PASS" if ct["passed"] else "FAIL",
                "measured": len(ct["checkpoints"]),
                "unit": "checkpoints verified",
            },
            {
                "check": "Interrupted + resumed training is bit-identical",
                "result": "PASS" if rd["passed"] else "FAIL",
                "measured": rd["max_abs_weight_diff"],
                "unit": "max abs weight difference",
            },
        ],
    )
    write(
        out,
        "parameters",
        [{"component": k, "parameters": n} for k, n in r["model"]["breakdown"].items()],
    )
    hw = r["hardware"]
    write(
        out,
        "run_facts",
        [
            {"fact": "parameters", "value": r["model"]["parameters"]},
            {"fact": "training_tokens", "value": r["training_tokens"]},
            {"fact": "stories", "value": r["dataset"]["documents"]},
            {"fact": "logical_cpus", "value": hw["logical_cpus"]},
            {"fact": "torch_threads", "value": hw["torch_threads"]},
            {"fact": "training_peak_rss_mb", "value": r["training_peak_rss_mb"]},
        ],
    )
    print("wrote", sorted(p.name for p in out.glob("*.json")))


if __name__ == "__main__":
    main(*sys.argv[1:3])
