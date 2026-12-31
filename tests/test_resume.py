"""Checkpointing: resuming is exact, and every checkpoint folder is self-contained."""

import json

import pytest
import torch

from g3scratch.data import prepare
from g3scratch.train import TrainConfig, load_model, train

STORY = "The little dog ran to the park. It saw a bird and barked. Then it went home happy."


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("resume")
    corpus = root / "corpus.txt"
    corpus.write_text("\n\n".join(f"{STORY} Day {i}." for i in range(200)))
    prepare(root / "data", text_file=str(corpus), vocab_size=280, max_docs=None, val_fraction=0.05)
    return root / "data"


def cfg(data_dir, out_dir, max_steps):
    return TrainConfig(
        data_dir=str(data_dir), out_dir=str(out_dir), preset="tiny",
        model_overrides={"vocab_size": 288, "d_model": 32, "n_layers": 6, "n_heads": 4,
                         "n_kv_heads": 2, "head_dim": 8, "ffn_dim": 64, "sliding_window": 8},
        seq_len=32, batch_size=4, max_steps=max_steps, lr=3e-3, warmup_steps=3,
        eval_every=10, eval_batches=2, log_every=10, save_every=10, device="cpu",
    )  # fmt: skip


def test_resumed_run_matches_uninterrupted_run(data_dir, tmp_path):
    straight = tmp_path / "straight"
    train(cfg(data_dir, straight, 40))

    split = tmp_path / "split"
    train(cfg(data_dir, split, 40), stop_at=20)  # "crash" after 20 of 40 steps
    train(cfg(data_dir, split, 40), resume=True)

    a, b = load_model(straight / "last"), load_model(split / "last")
    for (name, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        torch.testing.assert_close(pa, pb, msg=f"weights differ at {name}")

    def losses(d):
        rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text().splitlines()]
        return {r["step"]: r["loss"] for r in rows}

    assert losses(straight) == losses(split)


def test_resume_keeps_best_val_instead_of_resetting(data_dir, tmp_path):
    out = tmp_path / "run"
    train(cfg(data_dir, out, 20))
    state = torch.load(out / "last" / "trainer_state.pt", weights_only=False)
    assert state["best_val"] < float("inf")
    assert {"train_rng", "val_rng", "torch_rng"} <= state.keys()


def test_every_checkpoint_has_its_tokenizer(data_dir, tmp_path):
    out = tmp_path / "run"
    train(cfg(data_dir, out, 10))  # stops right after the first eval/save
    for d in ("best", "last"):
        assert (out / d / "tokenizer.json").exists()


def test_resume_from_stop_point_not_on_a_save_step(data_dir, tmp_path):
    # Regression: --stop-at 15 with save_every=10 used to resume from step 10.
    straight = tmp_path / "straight"
    train(cfg(data_dir, straight, 30))
    split = tmp_path / "split"
    train(cfg(data_dir, split, 30), stop_at=15)
    state = torch.load(split / "last" / "trainer_state.pt", weights_only=False)
    assert state["step"] == 15
    train(cfg(data_dir, split, 30), resume=True)
    a, b = load_model(straight / "last"), load_model(split / "last")
    for (name, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        torch.testing.assert_close(pa, pb, msg=f"weights differ at {name}")
    sessions = [json.loads(x) for x in (split / "train_sessions.jsonl").read_text().splitlines()]
    assert [(s["start_step"], s["end_step"]) for s in sessions] == [(0, 15), (15, 30)]
