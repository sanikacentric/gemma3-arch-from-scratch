"""G3Scratch-7M demo: a Gemma 3-architecture model built and trained from scratch.

Runs on a free ZeroGPU Space and also on plain CPU hardware:
- On ZeroGPU (SPACES_ZERO_GPU=true) the model is moved to CUDA at import time, as
  Hugging Face's ZeroGPU docs require, and generation runs inside @spaces.GPU.
- Anywhere else @spaces.GPU does nothing and the model runs on CPU (or a real GPU).
"""

from __future__ import annotations

import os
import time

import gradio as gr
import spaces
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.getenv("MODEL_ID", "saisanirose/g3scratch-7m")
GITHUB = "https://github.com/sanikacentric/gemma3-arch-from-scratch"

ON_ZERO_GPU = os.getenv("SPACES_ZERO_GPU", "").lower() in ("1", "true")
DEVICE = "cuda" if (ON_ZERO_GPU or torch.cuda.is_available()) else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).eval()
model.to(DEVICE)  # module level, as ZeroGPU requires

N_PARAMS = sum(p.numel() for p in model.parameters())


@spaces.GPU(duration=20)  # a 7.8M model needs seconds; a short limit keeps queue priority high
def complete(prompt: str, max_new_tokens: int, temperature: float, top_k: int, seed: int):
    prompt = (prompt or "").strip() or "Once upon a time"
    torch.manual_seed(int(seed))
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    sample = temperature > 0
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            do_sample=sample,
            temperature=float(temperature) if sample else None,
            top_k=int(top_k) if sample else None,
            top_p=0.95 if sample else None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    secs = time.perf_counter() - t0
    new = out.shape[1] - inputs["input_ids"].shape[1]
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    stats = f"{new} new tokens in {secs:.2f} s on {device.type.upper()} ({new / secs:.0f} tokens/s, includes the prompt pass)"
    return text, stats


with gr.Blocks(title="G3Scratch-7M") as demo:
    gr.Markdown(
        f"""# G3Scratch-7M: Gemma 3 architecture, built from scratch
A {N_PARAMS / 1e6:.1f}M-parameter model that reimplements Google DeepMind's **Gemma 3** decoder
architecture (5:1 local/global attention, dual RoPE, QK-norm, sandwich norms, GeGLU) in plain
PyTorch, trained from random weights on **TinyStories**. It writes short, simple children's stories
and knows nothing else.

[Model card](https://huggingface.co/{MODEL_ID}) · [Code and benchmarks]({GITHUB}) ·
Architecture: *Gemma 3 Technical Report* (Gemma Team, Google DeepMind, 2025, arXiv:2503.19786).
Independent educational project; not affiliated with Google and uses no Google weights."""
    )
    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(value="Once upon a time", label="Story opening", lines=2)
            max_new = gr.Slider(20, 300, value=150, step=10, label="Max new tokens")
            temp = gr.Slider(0.0, 1.5, value=0.8, step=0.05, label="Temperature (0 = greedy)")
            top_k = gr.Slider(1, 200, value=50, step=1, label="Top-k")
            seed = gr.Number(value=0, precision=0, label="Seed")
            btn = gr.Button("Write the story", variant="primary")
        with gr.Column():
            output = gr.Textbox(label="G3Scratch-7M continues...", lines=14)
            stats = gr.Markdown()
    gr.Examples(
        [["Once upon a time"], ["Lily found a shiny red ball in the park."], ["The little dog was sad because"]],
        inputs=[prompt],
    )
    btn.click(complete, [prompt, max_new, temp, top_k, seed], [output, stats])

if __name__ == "__main__":
    demo.launch()
