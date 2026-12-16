"""LLM client protocol and scale-aware capability calibration."""

from .client import LLMBackend, LLMResponse, OpenAICompatibleClient, extract_json_object
from .scale_adapter import ScaleAwareAdapter

__all__ = [
    "LLMBackend",
    "LLMResponse",
    "OpenAICompatibleClient",
    "ScaleAwareAdapter",
    "extract_json_object",
]
