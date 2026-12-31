"""Engineering benchmarks and validation for a trained checkpoint.

Everything here is measured, never estimated. Run all of it on one machine so the
comparisons (KV cache on/off, native GQA vs explicit K/V copies) share hardware:

    g3scratch benchmark --checkpoint runs/tiny/best --data-dir data --out benchmarks

Inference settings each run in a fresh subprocess, so their peak-memory numbers do
not contaminate each other.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from .data import TokenStream
from .generate import stream
from .model import Gemma3
from .tokenizer import TextTokenizer
from .train import TrainConfig, load_model, peak_rss_mb, train

PROMPTS = [
    "Once upon a time",
    "Lily found a shiny red ball in the park.",
    "The little dog was sad because",
    "Tom and his mom went to the market.",
    "One day, a big storm came to the forest.",
]


# ----------------------------------------------------------------------------- helpers


def hardware_info() -> dict:
    cpu = platform.processor() or ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    try:
        mem_kb = int(
            next(
                x for x in Path("/proc/meminfo").read_text().splitlines() if "MemTotal" in x
            ).split()[1]
        )
        info["ram_gb"] = round(mem_kb / 1024**2, 1)
    except (OSError, StopIteration):
        pass
    return info


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_size(ckpt: Path, model: Gemma3) -> dict:
    named = dict(model.named_parameters())
    groups = {
        "embedding (tied)": sum(p.numel() for n, p in named.items() if "embed" in n),
        "attention": sum(p.numel() for n, p in named.items() if "self_attn" in n),
        "feed_forward": sum(p.numel() for n, p in named.items() if ".mlp." in n),
        "norms": sum(p.numel() for n, p in named.items() if "norm" in n and "self_attn" not in n),
    }
    return {
        "parameters": model.num_params(),
        "breakdown": groups,
        "safetensors_mb": round((ckpt / "model.safetensors").stat().st_size / 1e6, 2),
        "dtype": str(next(model.parameters()).dtype),
    }


@torch.no_grad()
def eval_loss(
    model: Gemma3, data_dir: Path, split: str, seq_len: int, batches: int, bs: int
) -> dict:
    s = TokenStream(data_dir / f"{split}.bin", seq_len, seed=1234)
    losses = []
    model.eval()
    for _ in range(batches):
        x, y = s.batch(bs)
        losses.append(model(x, y)[1].item())
    loss = sum(losses) / len(losses)
    return {
        "loss": round(loss, 4),
        "perplexity": round(math.exp(loss), 3),
        "tokens_evaluated": batches * bs * seq_len,
    }


# ----------------------------------------------------------------------------- inference


def _infer_worker(ckpt: str, use_cache: bool, gqa_impl: str, new_tokens: int, runs: int) -> dict:
    """Runs inside a fresh process. Greedy decoding so every setting emits the same text."""
    torch.manual_seed(0)
    model = load_model(ckpt)
    model.cfg.gqa_impl = gqa_impl
    rss_after_load = peak_rss_mb()
    tok = TextTokenizer.load(Path(ckpt) / "tokenizer.json")
    ids = torch.tensor([tok.encode(PROMPTS[0])])
    gen = dict(max_new_tokens=new_tokens, temperature=0, stop_on_eos=False, use_cache=use_cache)
    list(stream(model, ids, **gen))  # warm-up
    ttfts, rates, outputs = [], [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        it = stream(model, ids, **gen)
        first = next(it)
        t1 = time.perf_counter()
        rest = list(it)
        t2 = time.perf_counter()
        ttfts.append((t1 - t0) * 1000)
        rates.append(len(rest) / (t2 - t1))
        outputs.append([first, *rest])
    ttfts.sort()
    rates.sort()
    return {
        "kv_cache": use_cache,
        "gqa_impl": gqa_impl,
        "prompt_tokens": ids.shape[1],
        "new_tokens": new_tokens,
        "runs": runs,
        "ttft_ms_median": round(ttfts[len(ttfts) // 2], 2),
        "decode_tok_per_s_median": round(rates[len(rates) // 2], 1),
        "decode_tok_per_s_all": [round(r, 1) for r in rates],
        "rss_after_model_load_mb": round(rss_after_load, 1),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "output_sha256": hashlib.sha256(json.dumps(outputs[0]).encode()).hexdigest()[:16],
        "identical_across_runs": all(o == outputs[0] for o in outputs),
    }


def inference_benchmarks(ckpt: Path, new_tokens: int = 200, runs: int = 5) -> list[dict]:
    rows = []
    for use_cache in (True, False):
        for gqa in ("native", "repeat"):
            cmd = [
                sys.executable,
                "-m",
                "g3scratch.bench",
                "_infer",
                str(ckpt),
                str(int(use_cache)),
                gqa,
                str(new_tokens),
                str(runs),
            ]
            out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
            rows.append(json.loads(out.strip().splitlines()[-1]))
    return rows


# ----------------------------------------------------------------------------- validation


@torch.no_grad()
def gqa_equivalence(model: Gemma3, data_dir: Path, seq_len: int) -> dict:
    x, _ = TokenStream(data_dir / "val.bin", seq_len, seed=7).batch(4)
    cfg = model.cfg  # shared by every Attention module
    cfg.gqa_impl = "native"
    la = model(x)[0]
    cfg.gqa_impl = "repeat"
    lb = model(x)[0]
    cfg.gqa_impl = "native"
    return {
        "n_heads": cfg.n_heads,
        "n_kv_heads": cfg.n_kv_heads,
        "max_abs_logit_diff": float((la - lb).abs().max()),
        "passed": bool(torch.allclose(la, lb, atol=1e-5, rtol=1e-5)),
    }


@torch.no_grad()
def hf_parity(model: Gemma3, ckpt: Path, data_dir: Path, seq_len: int) -> dict:
    from .hf_export import to_hf

    hf = to_hf(model)
    hf.config._attn_implementation = "eager"
    x, _ = TokenStream(data_dir / "val.bin", seq_len, seed=11).batch(4)
    ours, theirs = model(x)[0], hf(input_ids=x).logits
    tok = TextTokenizer.load(ckpt / "tokenizer.json")
    ids = torch.tensor([tok.encode(PROMPTS[0])])
    # Both decoders stop at <eos>. (Forcing a minimum length would make HF suppress
    # <eos> while ours emits it, so the outputs would differ for that reason alone.)
    n = 128
    eos = model.cfg.eos_token_id
    mine = list(stream(model, ids, max_new_tokens=n, temperature=0, stop_on_eos=True))
    ref = hf.generate(
        ids,
        max_new_tokens=n,
        do_sample=False,
        eos_token_id=eos,
        pad_token_id=model.cfg.pad_token_id,
    )[0, ids.shape[1] :].tolist()
    if eos in ref:
        ref = ref[: ref.index(eos)]
    import transformers

    return {
        "transformers": transformers.__version__,
        "sequence_length": seq_len,
        "max_abs_logit_diff": float((ours - theirs).abs().max()),
        "logits_allclose_1e-4": bool(torch.allclose(ours, theirs, atol=1e-4, rtol=1e-4)),
        "greedy_tokens_compared": len(mine),
        "greedy_tokens_identical": mine == ref,
    }


def checkpoint_tokenizers(run_dir: Path, data_dir: Path) -> dict:
    ref = sha256_file(data_dir / "tokenizer.json")
    res = {}
    for d in sorted(p for p in run_dir.iterdir() if p.is_dir()):
        t = d / "tokenizer.json"
        res[d.name] = {
            "has_tokenizer": t.exists(),
            "matches_dataset_tokenizer": t.exists() and sha256_file(t) == ref,
        }
    return {"checkpoints": res, "passed": all(v["matches_dataset_tokenizer"] for v in res.values())}


def resume_determinism(data_dir: Path, steps: int = 40) -> dict:
    """Train the full-size tiny model on real data straight through, and again with an
    interruption halfway plus --resume. Compare every weight and every logged loss."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def tc(out):
            return TrainConfig(
                data_dir=str(data_dir),
                out_dir=str(out),
                preset="tiny",
                seq_len=128,
                batch_size=8,
                max_steps=steps,
                warmup_steps=5,
                eval_every=10,
                eval_batches=2,
                log_every=10,
                save_every=10,
                device="cpu",
            )

        t0 = time.time()
        train(tc(tmp / "straight"))
        train(tc(tmp / "split"), stop_at=steps // 2)
        train(tc(tmp / "split"), resume=True)
        a, b = load_model(tmp / "straight" / "last"), load_model(tmp / "split" / "last")
        diffs = {
            n: float((pa - pb).abs().max())
            for (n, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items(), strict=True)
        }

        def losses(d):
            rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines()]
            return [r["loss"] for r in rows]

        la, lb = losses(tmp / "straight"), losses(tmp / "split")
        ha = sha256_file(tmp / "straight" / "last" / "model.safetensors")
        hb = sha256_file(tmp / "split" / "last" / "model.safetensors")
        return {
            "steps": steps,
            "interrupted_at": steps // 2,
            "max_abs_weight_diff": max(diffs.values()),
            "weights_bit_identical": ha == hb,
            "loss_curves_identical": la == lb,
            "final_loss": la[-1],
            "seconds": round(time.time() - t0, 1),
            "passed": ha == hb and la == lb,
        }


# ----------------------------------------------------------------------------- samples


@torch.no_grad()
def samples(model: Gemma3, ckpt: Path, n_tokens: int = 200) -> list[dict]:
    tok = TextTokenizer.load(ckpt / "tokenizer.json")
    out = []
    for i, p in enumerate(PROMPTS):
        torch.manual_seed(i)
        ids = torch.tensor([tok.encode(p)])
        gen = list(
            stream(model, ids, max_new_tokens=n_tokens, temperature=0.8, top_k=50, top_p=0.95)
        )
        out.append(
            {
                "prompt": p,
                "seed": i,
                "temperature": 0.8,
                "top_k": 50,
                "top_p": 0.95,
                "text": p + tok.decode(gen),
            }
        )
    return out


# ----------------------------------------------------------------------------- main


def run_all(
    ckpt: str | Path,
    data_dir: str | Path,
    out_dir: str | Path,
    run_dir: str | Path | None = None,
    resume_steps: int = 40,
) -> dict:
    ckpt, data_dir, out = Path(ckpt), Path(data_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_dir = Path(run_dir) if run_dir else ckpt.parent
    torch.manual_seed(0)
    model = load_model(ckpt)
    n_val = (data_dir / "val.bin").stat().st_size // 2
    seq = min(256, model.cfg.max_seq_len, n_val - 2)
    res: dict = {"hardware": hardware_info(), "checkpoint": str(ckpt)}
    res["model"] = model_size(ckpt, model)
    res["config"] = model.cfg.to_dict()
    meta = data_dir / "meta.json"
    if meta.exists():
        res["dataset"] = json.loads(meta.read_text())
    tc_path = ckpt / "train_config.json"
    if tc_path.exists():
        res["train_config"] = json.loads(tc_path.read_text())

    # training record
    m = run_dir / "metrics.jsonl"
    if m.exists():
        rows = [json.loads(x) for x in m.read_text().splitlines()]
        res["training_curve"] = [
            {k: r[k] for k in ("step", "loss", "val_loss") if k in r}
            for r in rows
            if "val_loss" in r or r["step"] % 25 == 0
        ]
        tps = [r["tok_per_s"] for r in rows if "tok_per_s" in r]
        res["training_throughput_tok_per_s_median"] = sorted(tps)[len(tps) // 2] if tps else None
    sess = run_dir / "train_sessions.jsonl"
    if sess.exists():
        ss = [json.loads(x) for x in sess.read_text().splitlines()]
        res["training_sessions"] = ss
        res["training_duration_s"] = round(sum(s["duration_s"] for s in ss), 1)
        res["training_tokens"] = sum(s["tokens"] for s in ss)
        res["training_peak_rss_mb"] = max(s["peak_rss_mb"] for s in ss)

    print("[bench] evaluating loss/perplexity", flush=True)
    res["eval"] = {
        "val": eval_loss(model, data_dir, "val", seq, 50, 16),
        "train": eval_loss(model, data_dir, "train", seq, 50, 16),
    }
    print("[bench] validation checks", flush=True)
    res["validation"] = {
        "gqa_native_vs_repeat": gqa_equivalence(model, data_dir, seq),
        "hf_parity": hf_parity(model, ckpt, data_dir, seq),
        "checkpoint_tokenizers": checkpoint_tokenizers(run_dir, data_dir),
    }
    print("[bench] inference timings", flush=True)
    res["inference"] = inference_benchmarks(ckpt)
    print("[bench] resume determinism on real data", flush=True)
    res["validation"]["resume_determinism"] = resume_determinism(data_dir, resume_steps)
    print("[bench] samples", flush=True)
    res["samples"] = samples(model, ckpt)

    (out / "results.json").write_text(json.dumps(res, indent=2))
    md = [
        "# Generated samples\n",
        f"Checkpoint: `{ckpt}` · sampling: temperature 0.8, top-k 50, top-p 0.95, 200 tokens max\n",
    ]
    for s in res["samples"]:
        md.append(f"## Prompt: {s['prompt']} (seed {s['seed']})\n\n{s['text']}\n")
    (out / "samples.md").write_text("\n".join(md))
    if m.exists():
        shutil.copy(m, out / "metrics.jsonl")
    if sess.exists():
        shutil.copy(sess, out / "train_sessions.jsonl")
    return res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_infer":
        _, _, ck, cache, gqa, n, runs = sys.argv
        print(json.dumps(_infer_worker(ck, bool(int(cache)), gqa, int(n), int(runs))))
