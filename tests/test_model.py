import pytest
import torch

from g3scratch import Gemma3, GemmaConfig, KVCache
from g3scratch.model import RMSNorm


def tiny_cfg(**kw) -> GemmaConfig:
    base = dict(
        vocab_size=97,
        d_model=32,
        n_layers=6,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        ffn_dim=64,
        sliding_window=8,
        max_seq_len=64,
    )
    return GemmaConfig(**{**base, **kw})


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def test_forward_shapes_and_loss():
    m = Gemma3(tiny_cfg())
    x = torch.randint(0, 97, (2, 20))
    logits, loss = m(x, x)
    assert logits.shape == (2, 20, 97)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_layer_pattern_is_five_local_one_global():
    cfg = tiny_cfg(n_layers=12)
    assert "".join("G" if cfg.is_global(i) else "L" for i in range(12)) == "LLLLLGLLLLLG"


def test_rmsnorm_zero_init_is_plain_rms_normalisation():
    n = RMSNorm(16)
    x = torch.randn(3, 16)
    expected = x / x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
    torch.testing.assert_close(n(x), expected)


def test_output_head_is_tied_to_embedding():
    m = Gemma3(tiny_cfg())
    assert m.lm_head_weight.data_ptr() == m.embed_tokens.weight.data_ptr()


def test_causal_future_tokens_do_not_change_past_logits():
    m = Gemma3(tiny_cfg()).eval()
    a = torch.randint(0, 97, (1, 24))
    b = a.clone()
    b[0, 12:] = torch.randint(0, 97, (12,))
    la, _ = m(a)
    lb, _ = m(b)
    torch.testing.assert_close(la[:, :12], lb[:, :12])


def test_sliding_window_limits_receptive_field():
    # One local layer: token p may only see positions (p-W, p].
    m = Gemma3(tiny_cfg(n_layers=1, global_every=99, sliding_window=4)).eval()
    a = torch.randint(0, 97, (1, 20))
    b = a.clone()
    b[0, :10] = (b[0, :10] + 1) % 97  # change everything before position 10
    la, _ = m(a)
    lb, _ = m(b)
    torch.testing.assert_close(la[:, 13:], lb[:, 13:])  # 13-3=10: window starts after the edit
    assert not torch.allclose(la[:, 12], lb[:, 12])  # position 12 still sees position 9


def test_global_layer_sees_everything():
    m = Gemma3(tiny_cfg(n_layers=1, global_every=1, sliding_window=4)).eval()
    a = torch.randint(0, 97, (1, 20))
    b = a.clone()
    b[0, 0] = (b[0, 0] + 1) % 97
    la, _ = m(a)
    lb, _ = m(b)
    assert not torch.allclose(la[:, -1], lb[:, -1])


def test_kv_cache_matches_full_forward_beyond_window():
    m = Gemma3(tiny_cfg()).eval()  # window 8, sequence 40 -> cache trimming is exercised
    x = torch.randint(0, 97, (2, 40))
    full, _ = m(x)
    cache = KVCache(m.cfg.n_layers)
    steps = [m(x[:, :5], cache=cache)[0]]
    for t in range(5, 40):
        steps.append(m(x[:, t : t + 1], cache=cache)[0])
    torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-5, rtol=1e-4)
    local_cache = cache.layers[0]
    assert local_cache.k.shape[2] == m.cfg.sliding_window  # local layers keep only the window
    assert cache.layers[5].k.shape[2] == 40  # global layer keeps everything


def test_can_overfit_a_single_batch():
    m = Gemma3(tiny_cfg())
    x = torch.randint(0, 97, (4, 16))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = None
    for _ in range(80):
        _, loss = m(x[:, :-1], x[:, 1:])
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2 * first


def test_rejects_positions_past_max_seq_len():
    m = Gemma3(tiny_cfg(max_seq_len=16))
    with pytest.raises(ValueError):
        m(torch.zeros(1, 17, dtype=torch.long))


def test_native_gqa_matches_explicit_kv_repeat():
    m = Gemma3(tiny_cfg(n_heads=4, n_kv_heads=1)).eval()
    x = torch.randint(0, 97, (2, 30))
    native, _ = m(x)
    m.cfg.gqa_impl = "repeat"
    repeat, _ = m(x)
    torch.testing.assert_close(native, repeat, atol=1e-6, rtol=1e-5)


def test_generation_identical_with_and_without_kv_cache():
    from g3scratch.generate import generate

    m = Gemma3(tiny_cfg()).eval()
    x = torch.randint(3, 97, (1, 4))
    a = generate(m, x, max_new_tokens=30, temperature=0, stop_on_eos=False, use_cache=True)
    b = generate(m, x, max_new_tokens=30, temperature=0, stop_on_eos=False, use_cache=False)
    assert a == b


def test_rejects_unknown_gqa_impl():
    with pytest.raises(ValueError):
        tiny_cfg(gqa_impl="fast")
