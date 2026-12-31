"""Autoregressive sampling with a KV cache (sliding-window-aware)."""

from __future__ import annotations

from collections.abc import Iterator

import torch

from .model import Gemma3, KVCache


def sample_next(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
) -> torch.Tensor:
    """logits: (B, V) -> (B, 1) token ids."""
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None and top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and 0 < top_p < 1:
        sorted_logits, idx = torch.sort(logits, descending=True)
        probs = sorted_logits.softmax(-1)
        drop = probs.cumsum(-1) - probs > top_p  # keep the smallest set reaching top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)
    return torch.multinomial(logits.softmax(-1), 1)


@torch.no_grad()
def stream(
    model: Gemma3,
    input_ids: torch.Tensor,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    stop_on_eos: bool = True,
    use_cache: bool = True,
) -> Iterator[int]:
    """Yield new token ids one at a time (batch size 1).

    use_cache=False re-runs the whole sequence for every new token. It exists only
    to measure what the KV cache saves; outputs are identical.
    """
    model.eval()
    limit = model.cfg.max_seq_len - input_ids.shape[1]
    cache = KVCache(model.cfg.n_layers) if use_cache else None
    seq = input_ids
    logits, _ = model(input_ids, cache=cache)  # prefill
    for _ in range(min(max_new_tokens, limit)):
        nxt = sample_next(logits[:, -1, :], temperature, top_k, top_p)
        tok = int(nxt.item())
        if stop_on_eos and tok == model.cfg.eos_token_id:
            return
        yield tok
        if use_cache:
            logits, _ = model(nxt, cache=cache)  # decode one token
        else:
            seq = torch.cat([seq, nxt], dim=1)
            logits, _ = model(seq)  # recompute everything


def generate(model: Gemma3, input_ids: torch.Tensor, **kwargs) -> list[int]:
    return list(stream(model, input_ids, **kwargs))
