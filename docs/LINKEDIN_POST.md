# LinkedIn post (draft)

I rebuilt Google's Gemma 3 from scratch. Then I proved it was right.

Last time I built Mistral 7B from scratch. This time I picked Gemma 3, because its design
answers a question every team running LLMs in production runs into: *how do you support
long context without the KV cache eating all your GPU memory?*

Gemma 3's answer is surprisingly simple:

🔹 5 local layers for every 1 global layer. Most layers only look at a short sliding window, and one in six sees everything, so the cache stays small.
🔹 Two RoPE frequencies: a short-range one for local layers and a long-range one (1M base) for global layers.
🔹 QK-norm instead of logit soft-capping, for more stable training.
🔹 "Sandwich" norms before and after every attention and MLP block.

What I built:
✅ ~250 lines of readable PyTorch: every component, no shortcuts
✅ A tokenizer and a model trained from random weights on TinyStories
✅ A sliding-window-aware KV cache
✅ A parity test against Hugging Face's reference Gemma 3: same logits, same generated tokens
✅ Published on Hugging Face, so it loads with one line of `transformers`
✅ CLI, configs, exact-resume checkpoints, CI and 19 tests, built like production code rather than a notebook

The part I'm proudest of is the parity test. A from-scratch model that only "looks like it
works" teaches you less than one you can *prove* matches the reference.

🤗 Model: https://huggingface.co/saisanirose/g3scratch-7m
💻 Code: https://github.com/sanikacentric/gemma3-arch-from-scratch
📄 Paper: Gemma 3 Technical Report (arXiv:2503.19786)

What architecture should I rebuild next?

#LLM #Gemma #PyTorch #GenerativeAI #MachineLearning #HuggingFace #AIEngineering
