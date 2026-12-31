---
title: G3Scratch-7M Demo
emoji: 💎
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
models:
  - saisanirose/g3scratch-7m
short_description: Gemma 3 architecture from scratch, trained on TinyStories
---

# G3Scratch-7M demo

Interactive demo for [saisanirose/g3scratch-7m](https://huggingface.co/saisanirose/g3scratch-7m):
a 7.8M-parameter model with Google DeepMind's Gemma 3 decoder architecture, implemented from
scratch in PyTorch and trained on TinyStories.

Code, tests and measured benchmarks: https://github.com/sanikacentric/gemma3-arch-from-scratch

Runs on free ZeroGPU hardware (generation runs inside `@spaces.GPU`, 20-second limit per call)
and also works unchanged on CPU hardware.
