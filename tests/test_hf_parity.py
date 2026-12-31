"""Our from-scratch model must match Hugging Face's reference Gemma 3 implementation."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from g3scratch import Gemma3, GemmaConfig  # noqa: E402
from g3scratch.hf_export import from_hf, to_hf  # noqa: E402


def cfg() -> GemmaConfig:
    return GemmaConfig(
        vocab_size=128,
        d_model=48,
        n_layers=7,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        ffn_dim=96,
        sliding_window=6,
        max_seq_len=64,
    )


def _randomise_norms(model):
    # Norm weights start at zero; perturb them so the test actually checks (1 + w).
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "norm" in n:
                p.normal_(0, 0.5)


@torch.no_grad()
def test_logits_match_transformers_gemma3():
    torch.manual_seed(0)
    ours = Gemma3(cfg()).eval()
    _randomise_norms(ours)
    theirs = to_hf(ours)
    theirs.config._attn_implementation = "eager"
    x = torch.randint(0, 128, (2, 30))  # 30 > window 6: local masking matters
    a, _ = ours(x)
    b = theirs(input_ids=x).logits
    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


@torch.no_grad()
def test_hf_generate_matches_our_greedy_decode():
    from g3scratch.generate import generate

    torch.manual_seed(1)
    ours = Gemma3(cfg()).eval()
    _randomise_norms(ours)
    theirs = to_hf(ours)
    x = torch.randint(3, 128, (1, 5))
    eos = ours.cfg.eos_token_id
    mine = generate(ours, x, max_new_tokens=20, temperature=0, stop_on_eos=True)
    ref = theirs.generate(x, max_new_tokens=20, do_sample=False, eos_token_id=eos)[0, 5:].tolist()
    ref = ref[: ref.index(eos)] if eos in ref else ref
    assert mine == ref


@torch.no_grad()
def test_round_trip_from_hf():
    torch.manual_seed(2)
    ours = Gemma3(cfg()).eval()
    back = from_hf(to_hf(ours))
    assert back.cfg.layer_types == ours.cfg.layer_types
    x = torch.randint(0, 128, (1, 20))
    torch.testing.assert_close(ours(x)[0], back(x)[0])
