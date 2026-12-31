"""Hugging Face Space demo (Gradio, free CPU Basic hardware)."""

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "saisanirose/g3scratch-7m"
tok = AutoTokenizer.from_pretrained(REPO)
model = AutoModelForCausalLM.from_pretrained(REPO).eval()


def complete(prompt: str, max_new_tokens: int, temperature: float) -> str:
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=int(max_new_tokens), do_sample=temperature > 0,
                             temperature=max(temperature, 1e-5), top_k=50, top_p=0.95)
    return tok.decode(out[0], skip_special_tokens=True)


demo = gr.Interface(
    fn=complete,
    inputs=[
        gr.Textbox(value="Once upon a time", label="Story opening"),
        gr.Slider(20, 300, value=150, step=10, label="Max new tokens"),
        gr.Slider(0.0, 1.5, value=0.8, step=0.05, label="Temperature"),
    ],
    outputs=gr.Textbox(label="G3Scratch continues..."),
    title="G3Scratch: Gemma 3 built from scratch",
    description="A tiny model with Gemma 3's architecture (5:1 local/global attention, QK-norm, "
    "sandwich norms, GeGLU), trained from random weights on TinyStories. "
    "Code: https://github.com/sanikacentric/gemma3-arch-from-scratch",
)

if __name__ == "__main__":
    demo.launch()
