"""Training loop: AdamW, warmup + cosine LR, grad accumulation, bf16 autocast,
gradient clipping, periodic eval, resumable safetensors checkpoints, JSONL metrics."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import platform
import resource
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .config import GemmaConfig
from .data import TokenStream
from .model import Gemma3

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    data_dir: str = "data"
    out_dir: str = "runs/tiny"
    preset: str = "tiny"
    model_overrides: dict = field(default_factory=dict)

    seq_len: int = 256
    batch_size: int = 32
    grad_accum: int = 1
    max_steps: int = 2000
    lr: float = 3e-3
    min_lr: float = 3e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0

    eval_every: int = 200
    eval_batches: int = 20
    log_every: int = 10
    save_every: int = 500
    seed: int = 1337
    device: str = "auto"
    compile: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> TrainConfig:
        import yaml

        raw = yaml.safe_load(Path(path).read_text()) or {}
        raw.update({k: v for k, v in overrides.items() if v is not None})
        if "betas" in raw:
            raw["betas"] = tuple(raw["betas"])
        return cls(**raw)


def pick_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far (Linux reports KiB, macOS bytes)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if platform.system() == "Darwin" else r / 1024


def lr_at(step: int, tc: TrainConfig) -> float:
    if step < tc.warmup_steps:
        return tc.lr * (step + 1) / tc.warmup_steps
    progress = min(1.0, (step - tc.warmup_steps) / max(1, tc.max_steps - tc.warmup_steps))
    return tc.min_lr + 0.5 * (tc.lr - tc.min_lr) * (1 + math.cos(math.pi * progress))


def make_optimizer(model: Gemma3, tc: TrainConfig) -> torch.optim.Optimizer:
    # No weight decay on norms (1-D) or the (tied) embedding.
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "embed" in name else decay).append(p)
    groups = [
        {"params": decay, "weight_decay": tc.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=tc.lr, betas=tc.betas, fused=torch.cuda.is_available())


# ------------------------------------------------------------------ checkpoints


def save_checkpoint(
    path: Path,
    model: Gemma3,
    opt=None,
    step: int = 0,
    tc=None,
    tokenizer: Path | None = None,
    extra: dict | None = None,
) -> None:
    """Write a self-contained checkpoint folder.

    Every folder gets the tokenizer, so `best/` is usable by `generate` even if the run
    is interrupted. `last/` also gets `trainer_state.pt` (optimizer, step, best loss and
    RNG states) so `--resume` continues exactly where the run stopped.
    """
    path.mkdir(parents=True, exist_ok=True)
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(state, path / "model.safetensors")
    model.cfg.save(path / "config.json")
    if tokenizer is not None and tokenizer.exists():
        (path / "tokenizer.json").write_bytes(tokenizer.read_bytes())
    if opt is not None:
        torch.save(
            {"optimizer": opt.state_dict(), "step": step, **(extra or {})},
            path / "trainer_state.pt",
        )
    if tc is not None:
        (path / "train_config.json").write_text(json.dumps(asdict(tc), indent=2))


def load_model(path: str | Path, device: str = "cpu") -> Gemma3:
    path = Path(path)
    model = Gemma3(GemmaConfig.load(path / "config.json"))
    model.load_state_dict(load_file(path / "model.safetensors", device="cpu"))
    return model.to(device)


# ------------------------------------------------------------------ loop


@torch.no_grad()
def evaluate(model, stream: TokenStream, tc: TrainConfig, device, ctx) -> float:
    model.eval()
    losses = []
    for _ in range(tc.eval_batches):
        x, y = stream.batch(tc.batch_size, device)
        with ctx:
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def train(tc: TrainConfig, resume: bool = False, stop_at: int | None = None) -> Path:
    """Train per `tc`. `stop_at` halts early without changing the LR schedule
    (used to test interruption + `--resume`)."""
    torch.manual_seed(tc.seed)
    device = pick_device(tc.device)
    out = Path(tc.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    meta = json.loads((Path(tc.data_dir) / "meta.json").read_text())
    cfg = GemmaConfig.from_preset(tc.preset, **tc.model_overrides)
    if cfg.vocab_size < meta["vocab_size"]:
        raise ValueError(f"model vocab {cfg.vocab_size} < tokenizer vocab {meta['vocab_size']}")
    if tc.seq_len > cfg.max_seq_len:
        raise ValueError("seq_len exceeds model max_seq_len")

    model = Gemma3(cfg).to(device)
    opt = make_optimizer(model, tc)
    start_step = 0
    best_val = float("inf")
    last = out / "last"
    tok_path = Path(tc.data_dir) / "tokenizer.json"
    train_stream = TokenStream(Path(tc.data_dir) / "train.bin", tc.seq_len, tc.seed)
    val_stream = TokenStream(Path(tc.data_dir) / "val.bin", tc.seq_len, tc.seed + 1)

    if resume and (last / "trainer_state.pt").exists():
        model.load_state_dict(load_file(last / "model.safetensors", device=str(device)))
        st = torch.load(last / "trainer_state.pt", map_location=device, weights_only=False)
        opt.load_state_dict(st["optimizer"])
        start_step = st["step"]
        # Restore everything that affects what happens next, so a resumed run is
        # identical to one that never stopped.
        best_val = st.get("best_val", best_val)
        if "train_rng" in st:
            train_stream.rng.bit_generator.state = st["train_rng"]
            val_stream.rng.bit_generator.state = st["val_rng"]
            torch.set_rng_state(st["torch_rng"])
        log.info("resumed from step %d (best val_loss %.4f)", start_step, best_val)

    log.info("device=%s params=%.2fM layers=%s", device, model.num_params() / 1e6, cfg.layer_types)
    fwd = torch.compile(model) if tc.compile else model

    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else contextlib.nullcontext()
    )

    metrics = (out / "metrics.jsonl").open("a")
    session_start = time.time()
    t0 = time.time()

    model.train()
    for step in range(start_step, min(tc.max_steps, stop_at or tc.max_steps)):
        lr = lr_at(step, tc)
        for g in opt.param_groups:
            g["lr"] = lr

        total = 0.0
        for _ in range(tc.grad_accum):
            x, y = train_stream.batch(tc.batch_size, device)
            with ctx:
                _, loss = fwd(x, y)
            (loss / tc.grad_accum).backward()
            total += loss.item() / tc.grad_accum
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip).item()
        opt.step()
        opt.zero_grad(set_to_none=True)

        rec = {"step": step + 1, "loss": round(total, 4), "lr": lr, "grad_norm": round(gnorm, 3)}
        if (step + 1) % tc.log_every == 0:
            dt = time.time() - t0
            toks = tc.log_every * tc.batch_size * tc.grad_accum * tc.seq_len
            rec["tok_per_s"] = int(toks / dt)
            t0 = time.time()
            log.info(
                "step %d | loss %.4f | lr %.2e | gnorm %.2f | %d tok/s",
                step + 1,
                total,
                lr,
                gnorm,
                rec["tok_per_s"],
            )
        if (step + 1) % tc.eval_every == 0 or step + 1 == tc.max_steps:
            val = evaluate(model, val_stream, tc, device, ctx)
            rec["val_loss"] = round(val, 4)
            log.info("step %d | val_loss %.4f | ppl %.1f", step + 1, val, math.exp(val))
            if val < best_val:
                best_val = val
                save_checkpoint(out / "best", model, tc=tc, tokenizer=tok_path)
        stopping = stop_at is not None and step + 1 == stop_at
        if (step + 1) % tc.save_every == 0 or step + 1 == tc.max_steps or stopping:
            extra = {
                "best_val": best_val,
                "train_rng": train_stream.rng.bit_generator.state,
                "val_rng": val_stream.rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
            }
            save_checkpoint(last, model, opt, step + 1, tc, tokenizer=tok_path, extra=extra)
        metrics.write(json.dumps(rec) + "\n")
        metrics.flush()

    metrics.close()
    end_step = min(tc.max_steps, stop_at or tc.max_steps)
    duration = time.time() - session_start
    tokens = (end_step - start_step) * tc.batch_size * tc.grad_accum * tc.seq_len
    session = {
        "start_step": start_step,
        "end_step": end_step,
        "duration_s": round(duration, 2),
        "tokens": tokens,
        "tokens_per_s": round(tokens / duration, 1) if duration > 0 else None,
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "device": str(device),
        "torch_threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "resumed": bool(resume and start_step > 0),
    }
    with (out / "train_sessions.jsonl").open("a") as f:
        f.write(json.dumps(session) + "\n")
    log.info("done. best val_loss=%.4f -> %s", best_val, out / "best")
    return out / "best"
