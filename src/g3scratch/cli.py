"""Command-line interface: `g3scratch <command>`."""

from __future__ import annotations

import argparse
import logging
import sys

import torch


def _info(a) -> None:
    from .config import GemmaConfig
    from .model import Gemma3

    m = Gemma3(GemmaConfig.from_preset(a.preset))
    c = m.cfg
    emb = m.embed_tokens.weight.numel()
    attn = sum(p.numel() for n, p in m.named_parameters() if "self_attn" in n)
    mlp = sum(p.numel() for n, p in m.named_parameters() if "mlp" in n)
    print(f"preset        : {a.preset}")
    print(f"parameters    : {m.num_params():,}")
    print(f"  embedding   : {emb:,} (tied with output head)")
    print(f"  attention   : {attn:,}")
    print(f"  feed-forward: {mlp:,}")
    print(
        "layer pattern : " + " ".join("G" if t == "full_attention" else "L" for t in c.layer_types)
    )
    print(
        f"window        : {c.sliding_window}  | rope local/global: "
        f"{c.rope_local_base:g}/{c.rope_global_base:g}"
    )


def _prepare(a) -> None:
    from .data import prepare

    prepare(
        a.out,
        dataset=a.dataset,
        text_file=a.text_file,
        text_field=a.text_field,
        vocab_size=a.vocab_size,
        max_docs=a.max_docs,
    )


def _train(a) -> None:
    from .train import TrainConfig, train

    tc = TrainConfig.from_yaml(
        a.config, max_steps=a.max_steps, device=a.device, data_dir=a.data_dir, out_dir=a.out_dir
    )
    train(tc, resume=a.resume, stop_at=a.stop_at)


def _generate(a) -> None:
    from .generate import stream
    from .tokenizer import TextTokenizer
    from .train import load_model, pick_device

    device = pick_device(a.device)
    model = load_model(a.checkpoint, device)
    tok = TextTokenizer.load(f"{a.checkpoint}/tokenizer.json")
    if a.seed is not None:
        torch.manual_seed(a.seed)
    ids = torch.tensor([tok.encode(a.prompt)], device=device)
    print(a.prompt, end="", flush=True)
    out: list[int] = []
    printed = ""
    for t in stream(
        model,
        ids,
        max_new_tokens=a.max_new_tokens,
        temperature=a.temperature,
        top_k=a.top_k,
        top_p=a.top_p,
    ):
        out.append(t)
        text = tok.decode(out)  # decode the whole tail so multi-byte chars render correctly
        print(text[len(printed) :], end="", flush=True)
        printed = text
    print()


def _benchmark(a) -> None:
    from .bench import run_all

    res = run_all(a.checkpoint, a.data_dir, a.out, run_dir=a.run_dir, resume_steps=a.resume_steps)
    print(f"wrote {a.out}/results.json (val ppl {res['eval']['val']['perplexity']})")


def _export(a) -> None:
    from .hf_export import export

    print(f"exported to {export(a.checkpoint, a.out, repo_id=a.repo_id, results=a.results)}")


def _push(a) -> None:
    from .hf_export import push

    print(push(a.folder, a.repo_id, private=a.private))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="g3scratch", description="Gemma 3, built from scratch.")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("info", help="show parameter counts and layer layout")
    s.add_argument("--preset", default="tiny")
    s.set_defaults(fn=_info)

    s = sub.add_parser("prepare-data", help="train tokenizer and tokenize a dataset")
    s.add_argument("--out", default="data")
    s.add_argument("--dataset", default="roneneldan/TinyStories")
    s.add_argument("--text-file", default=None, help="use a local .txt instead of a HF dataset")
    s.add_argument("--text-field", default="text")
    s.add_argument("--vocab-size", type=int, default=8192)
    s.add_argument("--max-docs", type=int, default=200_000)
    s.set_defaults(fn=_prepare)

    s = sub.add_parser("train", help="train a model from a YAML config")
    s.add_argument("--config", default="configs/tiny.yaml")
    s.add_argument("--max-steps", type=int)
    s.add_argument("--device")
    s.add_argument("--data-dir")
    s.add_argument("--out-dir")
    s.add_argument("--resume", action="store_true")
    s.add_argument("--stop-at", type=int, help="stop at this step (resume later with --resume)")
    s.set_defaults(fn=_train)

    s = sub.add_parser("generate", help="sample text from a checkpoint")
    s.add_argument("--checkpoint", default="runs/tiny/best")
    s.add_argument("--prompt", default="Once upon a time")
    s.add_argument("--max-new-tokens", type=int, default=200)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--top-k", type=int, default=50)
    s.add_argument("--top-p", type=float, default=0.95)
    s.add_argument("--seed", type=int)
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=_generate)

    s = sub.add_parser("benchmark", help="measure and validate a trained checkpoint")
    s.add_argument("--checkpoint", default="runs/tiny/best")
    s.add_argument("--data-dir", default="data")
    s.add_argument("--run-dir", default=None, help="folder with metrics.jsonl (default: parent)")
    s.add_argument("--out", default="benchmarks")
    s.add_argument("--resume-steps", type=int, default=40)
    s.set_defaults(fn=_benchmark)

    s = sub.add_parser("export-hf", help="convert a checkpoint to a transformers Gemma3 folder")
    s.add_argument("--checkpoint", default="runs/tiny/best")
    s.add_argument("--out", default="hf_export")
    s.add_argument(
        "--results",
        default=None,
        help="benchmarks/results.json to put measured numbers in the card",
    )
    s.add_argument("--repo-id", default="saisanirose/g3scratch-7m")
    s.set_defaults(fn=_export)

    s = sub.add_parser("push", help="upload an exported folder to the Hugging Face Hub")
    s.add_argument("--folder", default="hf_export")
    s.add_argument("--repo-id", default="saisanirose/g3scratch-7m")
    s.add_argument("--private", action="store_true")
    s.set_defaults(fn=_push)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    args.fn(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
