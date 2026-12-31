# G3Scratch: the Gemma 3 architecture, walked through

Source paper: *Gemma 3 Technical Report*, Gemma Team, Google DeepMind (2025), arXiv:2503.19786.
Every section points to the code in `src/g3scratch/model.py`. The trained 7.8M model is at
https://huggingface.co/saisanirose/g3scratch-7m and runs in the demo at
https://huggingface.co/spaces/saisanirose/g3scratch-demo.

![Architecture diagram](architecture.png)

## The big picture

```
tokens ─► Embedding × √d ─► [ L L L L L G ] × N ─► RMSNorm ─► Embeddingᵀ ─► logits
                               │
          each block:  x ─► RMSNorm ─► Attention ─► RMSNorm ─►(+)─► RMSNorm ─► GeGLU ─► RMSNorm ─►(+)
                         └──────────────────────────────────┘ └────────────────────────────────┘
```

`L` = local layer (sliding-window attention, RoPE base 10k). `G` = global layer (full attention, RoPE base 1M).

## The published model in numbers

| Component | Parameters | Share |
|---|---:|---:|
| Embedding (shared with the output head) | 2,097,152 | 26.9% |
| Attention, 6 layers (q 65,536 · k 16,384 · v 16,384 · o 65,536 · QK-norms 128 per layer) | 983,808 | 12.6% |
| GeGLU feed-forward, 6 layers (3 × 256 × 1,024 per layer) | 4,718,592 | 60.4% |
| RMSNorms (4 per layer + final) | 6,400 | 0.1% |
| **Total** | **7,805,952** | |

![Parameter distribution](img/parameters.png)

Measured on a free GitHub Actions CPU runner (full tables in [BENCHMARKS.md](BENCHMARKS.md)):
validation perplexity 7.64 after 24.6M training tokens; 194 tokens/s decoding with the KV cache vs
50 tokens/s without it (3.87×); native GQA 1.08× faster than copying K/V with the cache on.

## Gemma 3 vs Mistral 7B (what's new compared to the last build)

| Component | Mistral 7B | Gemma 3 |
|---|---|---|
| Attention span | Sliding window (4096) in **every** layer | **5 local : 1 global**; local window is small (1024 in the paper's larger models, 512 in 270M) |
| Positional encoding | RoPE, one base | RoPE with **two bases**: 10k local, 1M global |
| Attention stabiliser | none | **QK-norm** (RMSNorm on q and k) |
| Normalisation | Pre-norm only | **Sandwich**: pre- *and* post-norm around attention and MLP |
| RMSNorm scale | `x̂ · w`, w = 1 | `x̂ · (1 + w)`, w = 0 |
| Feed-forward | SwiGLU (SiLU gate) | **GeGLU** (tanh-GELU gate) |
| Embeddings | Untied, unscaled | **Tied** with output head, scaled by **√d** |
| head_dim | d_model / heads | **Decoupled** (e.g. 256 with d_model 640) |
| KV cache | Rolling buffer, all layers | Window-sized for local layers, full for global layers |

## 1. Interleaved local / global attention

`GemmaConfig.is_global(i)` returns true for every 6th layer. Local layers build the mask

```python
diff = q_pos - k_pos
mask = (diff >= 0) & (diff < window)   # causal + sliding window
```

**Why:** the KV cache is the memory bottleneck for long contexts. Only one layer in six
has to store keys for the whole sequence. The other five store just `window` keys. The
paper reports a large drop in KV-cache memory with little change in perplexity. Long-range
information still flows through the global layers.

*Tested by* `test_sliding_window_limits_receptive_field` and `test_global_layer_sees_everything`.

In the published model (window 128, 5 local + 1 global layers) the KV cache after a 205-token
generation holds about 422 KB instead of 615 KB, computed from the config at 512 bytes per token per
layer. The saving grows with context length: local layers stop growing at 128 tokens.

## 2. Two RoPE frequencies

The model holds two `RotaryEmbedding` tables. Local layers only look a few hundred tokens
back, so the classic base of 10,000 is enough. Global layers have to tell apart positions
across a 128K context, so they use a base of 1,000,000 (slower-rotating frequencies).

## 3. QK-norm

```python
q, k = self.q_norm(q), self.k_norm(k)   # RMSNorm over head_dim, before RoPE
```

Normalising queries and keys bounds the attention logits and stabilises training. Gemma 2
did this with tanh soft-capping of the logits. Gemma 3 replaces that with QK-norm.

## 4. Sandwich normalisation

Each sub-layer is wrapped as `x + PostNorm(SubLayer(PreNorm(x)))`. The post-norm keeps
every branch's contribution to the residual stream at a controlled scale.

## 5. `(1 + w)` RMSNorm

The weight starts at zero, so at initialisation every norm is a plain RMS normalisation.
The maths runs in float32 and casts back afterwards. This matches the reference
implementation exactly.

## 6. GeGLU

`down( gelu_tanh(gate(x)) * up(x) )`: the same gated design as Mistral's SwiGLU, with GELU
instead of SiLU.

## 7. Scaled, tied embeddings

Gemma 3's vocabulary has 262k entries, so tying the input embedding to the output head saves
a huge number of parameters. Multiplying embeddings by √d_model puts them on the same scale as
the rest of the residual stream.

## 8. KV cache with sliding-window trimming

`LayerCache.update` appends the new keys and values and attends over everything it holds.
Local layers then trim the cache back to the last `window` entries. Keys carry absolute
positions, so the mask stays correct after trimming.
`test_kv_cache_matches_full_forward_beyond_window` checks that decoding one token at a
time gives the same logits as one full forward pass.

## Proving correctness

`tests/test_hf_parity.py` builds a model, converts its weights into Hugging Face's
`Gemma3ForCausalLM`, and checks that:

1. the logits match to within 1e-4 on a sequence longer than the window,
2. greedy `generate()` from Transformers and our KV-cache decoder produce identical tokens,
3. converting to HF and back is lossless.

On the trained checkpoint the logits differ from `transformers` 5.27.1 by at most 1.05e-5, and 110
greedy tokens are identical ([VALIDATION_REPORT.md](VALIDATION_REPORT.md)).

So the published checkpoint runs on stock `transformers`, and you can also import Google's
`gemma-3-270m` weights into this code with `g3scratch.hf_export.from_hf`.
