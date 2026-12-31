"""Render README charts (static PNGs) from benchmarks/results.json.

Every number comes from results.json, which `g3scratch benchmark` measured.
Usage: python scripts/make_charts.py benchmarks/results.json docs/img
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def title(ax, t, sub=None):
    ax.set_title(t, loc="left", fontsize=13, fontweight="bold", color=INK, pad=22 if sub else 10)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9.5, color=INK2)


def training_curve(r, out):
    curve = r["training_curve"]
    tr = [(c["step"], c["loss"]) for c in curve]
    va = [(c["step"], c["val_loss"]) for c in curve if "val_loss" in c]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(*zip(*tr, strict=True), color=BLUE, lw=2, label="training loss (per step, sampled)")
    ax.plot(
        *zip(*va, strict=True),
        color=ORANGE,
        lw=2,
        marker="o",
        ms=6,
        mec="white",
        mew=1.5,
        label="validation loss",
    )
    sess = r.get("training_sessions", [])
    if len(sess) > 1:
        x = sess[0]["end_step"]
        ax.axvline(x, color=INK2, lw=1, ls="--")
        ax.text(
            x, ax.get_ylim()[1], f"  stopped at step {x}, resumed", color=INK2, fontsize=9, va="top"
        )
    ax.text(va[-1][0], va[-1][1], f"  {va[-1][1]:.3f}", color=INK, fontsize=10, va="center")
    ax.set_xlabel("training step")
    ax.set_ylabel("cross-entropy loss (nats)")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.9))
    title(
        ax,
        "Training on TinyStories",
        f"{r['model']['parameters']:,} parameters · same CPU runner for every step",
    )
    fig.savefig(out / "training_curve.png")
    plt.close(fig)


def inference(r, out):
    rows = r["inference"]
    groups = [("KV cache on", True), ("KV cache off", False)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, label, unit in (
        (axes[0], "decode_tok_per_s_median", "Decode speed", "tokens / s (higher is better)"),
        (axes[1], "ttft_ms_median", "Time to first token", "ms (lower is better)"),
    ):
        w = 0.36
        for j, (impl, color) in enumerate((("native", BLUE), ("repeat", ORANGE))):
            vals = [
                next(x[key] for x in rows if x["kv_cache"] == c and x["gqa_impl"] == impl)
                for _, c in groups
            ]
            xs = [i + (j - 0.5) * (w + 0.03) for i in range(len(groups))]
            bars = ax.bar(
                xs,
                vals,
                w,
                color=color,
                label="native GQA" if impl == "native" else "explicit K/V copies",
            )
            for b, v in zip(bars, vals, strict=True):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v,
                    f"{v:,.1f}" if v < 100 else f"{v:,.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=INK,
                )
        ax.set_xticks(range(len(groups)), [g for g, _ in groups])
        ax.set_ylabel(unit)
        ax.grid(axis="x", visible=False)
        title(ax, label)
    axes[0].legend(frameon=False, loc="upper right")
    n = rows[0]
    fig.text(
        0.0,
        -0.04,
        f"Greedy decoding, {n['new_tokens']} new tokens, median of {n['runs']} runs after a warm-up; "
        "each setting in a fresh process on the same machine. Outputs identical in all four settings.",
        fontsize=9,
        color=INK2,
    )
    fig.tight_layout()
    fig.savefig(out / "inference.png")
    plt.close(fig)


def params(r, out):
    b = r["model"]["breakdown"]
    items = sorted(b.items(), key=lambda kv: kv[1])
    total = r["model"]["parameters"]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.barh([k for k, _ in items], [v for _, v in items], color=BLUE, height=0.55)
    for i, (_, v) in enumerate(items):
        ax.text(v, i, f"  {v:,}  ({v / total:.1%})", va="center", fontsize=10, color=INK)
    ax.set_xlim(0, max(b.values()) * 1.45)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:g}M"))
    ax.set_xlabel("parameters")
    title(ax, "Where the parameters are", f"total {total:,}")
    fig.savefig(out / "parameters.png")
    plt.close(fig)


def main(results: str, out_dir: str) -> None:
    r = json.loads(Path(results).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if r.get("training_curve"):
        training_curve(r, out)
    inference(r, out)
    params(r, out)
    print(f"charts written to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
