"""End-to-end: prepare data -> train -> generate -> export to transformers."""

import json

import pytest
import torch

from tinygemma.cli import main
from tinygemma.data import prepare
from tinygemma.train import TrainConfig, load_model, train

STORY = (
    "Once upon a time there was a little cat named Tom. Tom liked to play in the sun. "
    "One day Tom found a red ball. He was very happy and played all day."
)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    corpus = root / "corpus.txt"
    corpus.write_text("\n\n".join(f"{STORY} Story number {i}." for i in range(300)))
    prepare(root / "data", text_file=str(corpus), vocab_size=300, max_docs=None, val_fraction=0.05)
    tc = TrainConfig(
        data_dir=str(root / "data"),
        out_dir=str(root / "run"),
        preset="tiny",
        model_overrides={
            "vocab_size": 320,
            "d_model": 64,
            "n_layers": 6,
            "head_dim": 16,
            "ffn_dim": 128,
            "sliding_window": 16,
        },
        seq_len=64,
        batch_size=8,
        max_steps=60,
        lr=3e-3,
        warmup_steps=5,
        eval_every=30,
        eval_batches=2,
        log_every=20,
        save_every=30,
        device="cpu",
    )
    best = train(tc)
    return root, best


def test_training_reduces_loss(run):
    root, _ = run
    rows = [json.loads(line) for line in (root / "run" / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["loss"] < rows[0]["loss"] * 0.5
    assert "val_loss" in rows[-1]


def test_checkpoint_reload_and_generate(run, capsys):
    _, best = run
    m = load_model(best)
    assert m.cfg.vocab_size == 320
    main(
        [
            "generate",
            "--checkpoint",
            str(best),
            "--prompt",
            "Once upon",
            "--max-new-tokens",
            "10",
            "--seed",
            "0",
            "--device",
            "cpu",
        ]
    )
    assert capsys.readouterr().out.startswith("Once upon")


def test_export_loads_in_transformers(run, tmp_path):
    pytest.importorskip("transformers")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from tinygemma.hf_export import export

    _, best = run
    out = export(best, tmp_path / "hf", repo_id="sanikacentric/test")
    hf = AutoModelForCausalLM.from_pretrained(out).eval()
    tok = AutoTokenizer.from_pretrained(out)
    ids = tok("Once upon a time", return_tensors="pt").input_ids
    assert ids[0, 0].item() == 2  # <bos>
    ours = load_model(best).eval()
    with torch.no_grad():
        torch.testing.assert_close(ours(ids)[0], hf(input_ids=ids).logits, atol=1e-4, rtol=1e-4)
    assert "sanikacentric/test" in (out / "README.md").read_text()
