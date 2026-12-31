# Engineering validation report

Generated from [`benchmarks/results.json`](../benchmarks/results.json) and the CI logs of the training run. Each check below ran on the trained 7.8M checkpoint or on real TinyStories data.

## Test suite and code quality

- pytest on the training runner: **23 passed in 11.48s**
- ruff lint and format check: **All checks passed! / 15 files already formatted**

## Summary

| Check | Result | Evidence |
|---|---|---|
| Hugging Face numerical parity (logits) | PASS | max abs logit difference 1.05e-05 over 4 × 256 tokens vs transformers 5.27.1 `Gemma3ForCausalLM` |
| Hugging Face greedy decoding | PASS | 110 generated tokens identical to `transformers.generate()` (both stop at end-of-story) |
| Native GQA compatibility | PASS | `enable_gqa` vs explicit K/V copies: max abs logit difference 0.00e+00 (4 query heads share 1 KV head) |
| Every checkpoint contains its tokenizer | PASS | `best/` matches, `last/` matches (SHA-256 vs dataset tokenizer) |
| Deterministic checkpoint recovery | PASS | full 7.8M model, 40 steps on TinyStories, interrupted at step 20 and resumed: weights bit-identical = True, loss curves identical = True, max weight difference 0.0 |
| Production run went through a real stop and resume | PASS | session 1 ended at step 1500, session 2 resumed at step 1500 |

## Defects found during this validation and fixed

1. **Resume from a stop point that is not a save step redid work.** `--stop-at 15` with checkpoints every 10 steps stopped without saving, so `--resume` restarted at step 10. Fix: always save `last/` at the stop step. Regression test: `tests/test_resume.py::test_resume_from_stop_point_not_on_a_save_step` (fails before the fix, passes after).
2. **Greedy parity check compared different stopping rules.** Forcing `min_new_tokens` makes transformers suppress end-of-story while our decoder emits it, so on a smoke-test model the outputs diverged although logits matched to about 1e-6. Fix: both decoders stop at end-of-story; applied in the benchmark and in `tests/test_hf_parity.py`.

## How to reproduce

```bash
pip install -e ".[dev,data]"
pytest -q
g3scratch prepare-data --out data --max-docs 200000
g3scratch train --config configs/tiny.yaml --stop-at 1500 && g3scratch train --config configs/tiny.yaml --resume
g3scratch benchmark --checkpoint runs/tiny/best --data-dir data --out benchmarks
```

Or run the **Train and benchmark on TinyStories** workflow from the Actions tab (free on a public repository).
