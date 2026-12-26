"""Model adapters for frozen VLMs used in RQ1."""

from .base import BaseVLMAdapter, GenerationResult, PrefillResult, PreparedPrompt
from .qwen25_vl import Qwen25VLAdapter
from .smolvlm2 import SmolVLM2Adapter
from ..config import ModelSpec


def load_vlm_adapter(spec: ModelSpec, device: str | None = None) -> BaseVLMAdapter:
    """Instantiate and load the appropriate frozen VLM adapter."""
    if spec.family == "qwen25_vl":
        return Qwen25VLAdapter.from_pretrained(spec, device=device)
    if spec.family == "smolvlm2":
        return SmolVLM2Adapter.from_pretrained(spec, device=device)
    raise ValueError(f"Unsupported model family: {spec.family}")


__all__ = [
    "BaseVLMAdapter",
    "GenerationResult",
    "PrefillResult",
    "PreparedPrompt",
    "Qwen25VLAdapter",
    "SmolVLM2Adapter",
    "load_vlm_adapter",
]
