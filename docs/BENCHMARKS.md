# Benchmarks (measured)

All numbers below were measured by `g3scratch benchmark` on the machine listed, in the same GitHub Actions job that trained the model. Raw data: [`benchmarks/results.json`](../benchmarks/results.json). Nothing here is estimated or simulated.

## Hardware

| | |
|---|---|
| Machine | GitHub Actions `ubuntu-latest` standard runner (free for public repos) |
| CPU | AMD EPYC 7763 64-Core Processor |
| Logical CPUs / torch threads | 4 / 2 |
| RAM | 15.6 GB |
| GPU | none (CPU only) |
| Software | Python 3.12.16, PyTorch 2.16.0+cpu, transformers 5.27.1 |
| OS | Linux-7.0.0-1024-azure-x86_64-with-glibc2.43 |

## Model

| | |
|---|---|
| Parameters | 7,805,952 |
| &nbsp;&nbsp;embedding (tied) | 2,097,152 (26.9%) |
| &nbsp;&nbsp;attention | 983,808 (12.6%) |
| &nbsp;&nbsp;feed_forward | 4,718,592 (60.4%) |
| &nbsp;&nbsp;norms | 6,400 (0.1%) |
| Checkpoint size (safetensors, float32) | 31.23 MB |

## Training

| | |
|---|---|
| Dataset | roneneldan/TinyStories · 199,955 stories · 44,075,443 train tokens · 415,249 held-out validation tokens |
| Tokenizer | byte-level BPE trained from scratch, vocab 8,192 |
| Steps × batch × sequence | 3000 × 32 × 256 = 24,576,000 tokens seen |
| Optimizer | AdamW (β (0.9, 0.95), weight decay 0.1), peak LR 0.003 → 0.0003 cosine, 100 warm-up steps, clip 1.0 |
| Wall-clock training time | 3h 06m 29s (sum of both sessions) |
| Training throughput | 2,196 tokens/s overall · median logged 2,258 tokens/s |
| Peak training memory (RSS) | 3,930 MB |

| Session | Steps | Duration | Tokens/s | Peak RSS (MB) | Resumed |
|---|---|---:|---:|---:|---|
| 1 | 0 → 1500 | 1h 32m 48s | 2,207 | 3,929 | no |
| 2 | 1500 → 3000 | 1h 33m 42s | 2,186 | 3,930 | yes |

## Quality

Evaluated on 50 batches of 16 × 256 tokens per split (fixed seed).

| Split | Loss (nats/token) | Perplexity | Tokens evaluated |
|---|---:|---:|---:|
| Validation (held-out stories) | 2.0333 | 7.639 | 204,800 |
| Training | 1.8878 | 6.605 | 204,800 |

| Step | Validation loss |
|---:|---:|
| 250 | 3.0372 |
| 500 | 2.6784 |
| 750 | 2.5163 |
| 1000 | 2.3921 |
| 1250 | 2.3176 |
| 1500 | 2.2471 |
| 1750 | 2.2074 |
| 2000 | 2.138 |
| 2250 | 2.1383 |
| 2500 | 2.0863 |
| 2750 | 2.0522 |
| 3000 | 2.0262 |

## Inference

Greedy decoding of 200 new tokens after a 5-token prompt, batch size 1. Each setting runs in a fresh process: one warm-up, then the median of 5 timed runs. Time to first token covers the prompt pass plus the first sampled token. Peak RSS is the whole process (Python, PyTorch and the model), so compare rows rather than reading it as model memory.

| KV cache | GQA implementation | Decode tok/s (median) | Time to first token (ms, median) | Peak RSS (MB) | RSS after model load (MB) | Output hash |
|---|---|---:|---:|---:|---:|---|
| on | native | 193.5 | 7.81 | 743.0 | 743.0 | `7e88ea6573f06d4a` |
| on | repeat | 178.9 | 8.18 | 743.0 | 743.0 | `7e88ea6573f06d4a` |
| off | native | 50.0 | 8.18 | 743.0 | 743.0 | `7e88ea6573f06d4a` |
| off | repeat | 49.7 | 8.23 | 743.0 | 743.0 | `7e88ea6573f06d4a` |

- **KV cache:** 3.87× faster decoding with the cache on (native GQA).
- **Native GQA vs explicit K/V copies:** 1.08× with the cache, 1.01× without.
- **Same output in all four settings:** PASS (identical token hash), and every run repeated exactly: PASS.

## How to read these numbers

- **Run-to-run spread (decode tokens/s, min–max of the timed runs):** cache on + native: 185.4–203.0; cache on + repeat: 177.1–186.0; cache off + native: 49.1–50.2; cache off + repeat: 49.5–50.0. With the cache on, native GQA's range sits almost entirely above the explicit-copy range; without the cache the two are indistinguishable.
- **Threads:** PyTorch used 2 threads on this 4-vCPU runner (it defaults to one thread per physical core; the runner has 2 cores × 2 hyper-threads). Training and inference both ran this way, so every comparison shares the same setting.
- **Memory:** peak RSS was 743 MB in every setting, equal to the RSS right after loading the model (743 MB). For a 7.8M-parameter model, Python + PyTorch dominate process memory, so this measurement cannot separate the settings. It is reported, not used to rank them.
- **KV cache size (computed from the config, not measured):** 512 bytes per token per layer (K and V, 1 KV head × 64 dims, float32). After the 205-token benchmark generation the window-trimmed cache holds 422 KB (5 local layers keep 128 tokens, 1 global layer keeps all 205); without trimming it would be 615 KB. Grouped-query attention already makes it 4× smaller than one KV head per query head.
