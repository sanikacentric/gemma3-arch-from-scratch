"""Bridge to Hugging Face `transformers`.

* ``to_hf``   : G3Scratch -> ``Gemma3ForCausalLM`` (so anyone can load the published
                model with ``AutoModelForCausalLM.from_pretrained``).
* ``from_hf`` : ``Gemma3ForCausalLM`` -> G3Scratch (e.g. load google/gemma-3-270m).
* ``export``  : write a ready-to-upload folder (weights, config, tokenizer, model card).
* ``push``    : upload that folder to the Hub.

Because our parameter names mirror HF's, conversion is just a ``model.`` prefix.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .config import GemmaConfig
from .model import Gemma3
from .tokenizer import BOS_ID, EOS_ID, PAD_ID


def to_hf_config(cfg: GemmaConfig):
    from transformers import Gemma3TextConfig

    common = dict(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.d_model,
        intermediate_size=cfg.ffn_dim,
        num_hidden_layers=cfg.n_layers,
        num_attention_heads=cfg.n_heads,
        num_key_value_heads=cfg.n_kv_heads,
        head_dim=cfg.head_dim,
        query_pre_attn_scalar=int(cfg.query_pre_attn_scalar),
        sliding_window=cfg.sliding_window,
        max_position_embeddings=cfg.max_seq_len,
        rms_norm_eps=cfg.rms_eps,
        hidden_activation="gelu_pytorch_tanh",
        layer_types=cfg.layer_types,
        attn_logit_softcapping=None,
        final_logit_softcapping=None,
        tie_word_embeddings=True,
        pad_token_id=cfg.pad_token_id,
        eos_token_id=cfg.eos_token_id,
        bos_token_id=cfg.bos_token_id,
    )
    if "rope_parameters" in Gemma3TextConfig().to_dict():  # transformers >= 5
        rope = dict(
            rope_parameters={
                "sliding_attention": {"rope_type": "default", "rope_theta": cfg.rope_local_base},
                "full_attention": {"rope_type": "default", "rope_theta": cfg.rope_global_base},
            }
        )
    else:  # transformers 4.5x
        rope = dict(
            rope_theta=cfg.rope_global_base,
            rope_local_base_freq=cfg.rope_local_base,
            rope_scaling=None,
        )
    return Gemma3TextConfig(**common, **rope)


def _rope_bases(hf_cfg) -> tuple[float, float]:
    rp = getattr(hf_cfg, "rope_parameters", None)
    if isinstance(rp, dict) and "full_attention" in rp:
        return rp["sliding_attention"]["rope_theta"], rp["full_attention"]["rope_theta"]
    return hf_cfg.rope_local_base_freq, hf_cfg.rope_theta


def from_hf_config(hf_cfg) -> GemmaConfig:
    types = list(hf_cfg.layer_types)
    globals_ = [i for i, t in enumerate(types) if t == "full_attention"]
    every = (globals_[0] + 1) if globals_ else len(types) + 1
    local, glob = _rope_bases(hf_cfg)
    cfg = GemmaConfig(
        vocab_size=hf_cfg.vocab_size,
        d_model=hf_cfg.hidden_size,
        n_layers=hf_cfg.num_hidden_layers,
        n_heads=hf_cfg.num_attention_heads,
        n_kv_heads=hf_cfg.num_key_value_heads,
        head_dim=hf_cfg.head_dim,
        ffn_dim=hf_cfg.intermediate_size,
        sliding_window=hf_cfg.sliding_window,
        global_every=every,
        rope_local_base=local,
        rope_global_base=glob,
        max_seq_len=hf_cfg.max_position_embeddings,
        rms_eps=hf_cfg.rms_norm_eps,
        query_pre_attn_scalar=hf_cfg.query_pre_attn_scalar,
    )
    if cfg.layer_types != types:
        raise ValueError("HF layer_types is not a regular every-Nth-global pattern")
    return cfg


def to_hf(model: Gemma3):
    from transformers import Gemma3ForCausalLM

    hf = Gemma3ForCausalLM(to_hf_config(model.cfg))
    sd = {f"model.{k}": v for k, v in model.state_dict().items()}
    sd["lm_head.weight"] = model.embed_tokens.weight
    missing, unexpected = hf.load_state_dict(sd, strict=False)
    missing = [m for m in missing if "rotary" not in m]
    if missing or unexpected:
        raise RuntimeError(f"conversion mismatch: missing={missing} unexpected={unexpected}")
    return hf.eval()


def from_hf(hf_model, max_seq_len: int | None = None) -> Gemma3:
    cfg = from_hf_config(hf_model.config)
    if max_seq_len:
        cfg.max_seq_len = max_seq_len  # keep RoPE tables small for big-context checkpoints
    model = Gemma3(cfg)
    sd = {
        k.removeprefix("model."): v
        for k, v in hf_model.state_dict().items()
        if k.startswith("model.") and "rotary" not in k
    }
    model.load_state_dict(sd)
    return model.eval()


def _hf_tokenizer(tokenizer_json: Path):
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_json),
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
        model_max_length=None,
    )


def export(
    ckpt_dir: str | Path,
    out_dir: str | Path,
    repo_id: str | None = None,
    results: str | Path | None = None,
) -> Path:
    from .card import render_model_card
    from .train import load_model

    ckpt, out = Path(ckpt_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(ckpt)
    hf = to_hf(model)
    hf.config.torch_dtype = torch.float32
    hf.save_pretrained(out, safe_serialization=True)

    tok = _hf_tokenizer(ckpt / "tokenizer.json")
    tok.add_bos_token = True
    tok.save_pretrained(out)
    (out / "g3scratch_config.json").write_text(json.dumps(model.cfg.to_dict(), indent=2))

    stats = {}
    for name in ("train_config.json",):
        if (ckpt / name).exists():
            stats["train_config"] = json.loads((ckpt / name).read_text())
    if results and Path(results).exists():
        stats["results"] = json.loads(Path(results).read_text())
    (out / "README.md").write_text(render_model_card(model, repo_id=repo_id, **stats))
    assert (PAD_ID, EOS_ID, BOS_ID) == (
        model.cfg.pad_token_id,
        model.cfg.eos_token_id,
        model.cfg.bos_token_id,
    )
    return out


def push(folder: str | Path, repo_id: str, private: bool = False, token: str | None = None) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    info = api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload G3Scratch (Gemma 3 from scratch)",
    )
    return str(info)
