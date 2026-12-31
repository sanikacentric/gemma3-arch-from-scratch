"""G3Scratch: the Gemma 3 decoder architecture, built from scratch in PyTorch."""

from .config import PRESETS, GemmaConfig
from .generate import generate, stream
from .model import Gemma3, KVCache

__all__ = ["Gemma3", "GemmaConfig", "KVCache", "PRESETS", "generate", "stream"]
__version__ = "0.1.0"
