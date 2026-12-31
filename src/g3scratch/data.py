"""Dataset preparation: text -> tokenizer -> flat uint16 token files (memmapped)."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from .tokenizer import TextTokenizer, train_tokenizer

log = logging.getLogger(__name__)


def iter_hf_dataset(name: str, split: str, text_field: str, max_docs: int | None) -> Iterator[str]:
    from datasets import load_dataset  # optional dependency

    ds = load_dataset(name, split=split, streaming=True)
    for i, row in enumerate(ds):
        if max_docs is not None and i >= max_docs:
            break
        text = row[text_field].strip()
        if text:
            yield text


def iter_text_file(path: str | Path, max_docs: int | None) -> Iterator[str]:
    """One document per blank-line-separated paragraph."""
    docs = [d.strip() for d in Path(path).read_text(encoding="utf-8").split("\n\n")]
    for i, d in enumerate(x for x in docs if x):
        if max_docs is not None and i >= max_docs:
            break
        yield d


def _write_tokens(docs: list[str], tok: TextTokenizer, out: Path) -> int:
    ids: list[int] = []
    for d in docs:
        ids.extend(tok.encode(d, bos=True, eos=True))
    arr = np.asarray(ids, dtype=np.uint16)
    arr.tofile(out)
    return len(arr)


def prepare(
    out_dir: str | Path,
    *,
    dataset: str | None = "roneneldan/TinyStories",
    text_file: str | None = None,
    text_field: str = "text",
    vocab_size: int = 8192,
    max_docs: int | None = 200_000,
    val_fraction: float = 0.01,
) -> dict:
    if vocab_size > 65_535:
        raise ValueError("uint16 storage supports vocab_size <= 65535")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if text_file:
        docs = list(iter_text_file(text_file, max_docs))
    else:
        docs = list(iter_hf_dataset(dataset, "train", text_field, max_docs))
    if len(docs) < 2:
        raise ValueError("need at least 2 documents")
    log.info("loaded %d documents", len(docs))

    tok = TextTokenizer(train_tokenizer(docs, vocab_size))
    tok.save(out / "tokenizer.json")

    n_val = max(1, int(len(docs) * val_fraction))
    stats = {
        "source": text_file or dataset,
        "documents": len(docs),
        "vocab_size": tok.vocab_size,
        "train_tokens": _write_tokens(docs[n_val:], tok, out / "train.bin"),
        "val_tokens": _write_tokens(docs[:n_val], tok, out / "val.bin"),
    }
    (out / "meta.json").write_text(json.dumps(stats, indent=2))
    log.info("data ready: %s", stats)
    return stats


class TokenStream:
    """Samples random contiguous windows from a flat token file."""

    def __init__(self, path: str | Path, seq_len: int, seed: int = 0) -> None:
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        if len(self.data) <= seq_len + 1:
            raise ValueError(f"{path} has {len(self.data)} tokens; need > seq_len+1")
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)

    def batch(self, batch_size: int, device: str | torch.device = "cpu"):
        starts = self.rng.integers(0, len(self.data) - self.seq_len - 1, size=batch_size)
        chunk = np.stack([self.data[s : s + self.seq_len + 1].astype(np.int64) for s in starts])
        t = torch.from_numpy(chunk)
        return t[:, :-1].to(device), t[:, 1:].to(device)
