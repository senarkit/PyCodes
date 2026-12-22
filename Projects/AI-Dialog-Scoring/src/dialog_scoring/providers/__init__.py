"""Scoring provider registry and factory."""

from __future__ import annotations

from typing import Optional

from .base import ScoringProvider
from .gemini_provider import GeminiScoringProvider
from .heuristic import HeuristicScoringProvider
from .ollama_provider import OllamaScoringProvider
from .openai_provider import OpenAIScoringProvider

AVAILABLE_PROVIDERS = ("heuristic", "openai", "gemini", "ollama")


def get_provider(
    name: str = "heuristic",
    model: Optional[str] = None,
    **kwargs: object,
) -> ScoringProvider:
    """Instantiate a scoring provider by name."""
    key = name.strip().lower()
    if key == "heuristic":
        return HeuristicScoringProvider(model_name=model or "rule-qa-v1")
    if key == "openai":
        return OpenAIScoringProvider(model=model, **kwargs)  # type: ignore[arg-type]
    if key == "gemini":
        return GeminiScoringProvider(model=model, **kwargs)  # type: ignore[arg-type]
    if key == "ollama":
        return OllamaScoringProvider(model=model, **kwargs)  # type: ignore[arg-type]
    raise ValueError(
        f"Unknown provider {name!r}. Choose one of: {', '.join(AVAILABLE_PROVIDERS)}"
    )


__all__ = [
    "AVAILABLE_PROVIDERS",
    "GeminiScoringProvider",
    "HeuristicScoringProvider",
    "OllamaScoringProvider",
    "OpenAIScoringProvider",
    "ScoringProvider",
    "get_provider",
]
