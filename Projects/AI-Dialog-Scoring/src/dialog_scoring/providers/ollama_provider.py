"""Local Ollama REST API structured JSON scoring provider."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Mapping, Optional

from ..prompts import SCORING_SYSTEM_PROMPT, build_scoring_user_prompt
from ..rubric import DEFAULT_RUBRIC
from ..schemas import Dialog, DimensionName, RubricCriterion, ScoreResult
from .base import (
    ScoringProvider,
    extract_json_object,
    parse_score_result_payload,
    post_json,
)


class OllamaScoringProvider(ScoringProvider):
    """Calls a local Ollama server's `/api/chat` endpoint with `format=json`."""

    def __init__(
        self,
        model: Optional[str] = None,
        host: Optional[str] = None,
        temperature: float = 0.0,
        timeout: float = 120.0,
    ) -> None:
        self.name = "ollama"
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.1")
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    def _chat(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.host}/api/chat"
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": self.temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        response = post_json(url, payload, timeout=self.timeout)
        return response["message"]["content"]

    def generate_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        raw = self._chat(system_prompt, user_prompt)
        return extract_json_object(raw)

    def score_dialog(
        self,
        dialog: Dialog,
        rubric: Mapping[DimensionName, RubricCriterion] = DEFAULT_RUBRIC,
    ) -> ScoreResult:
        t0 = time.perf_counter()
        user_prompt = build_scoring_user_prompt(dialog, rubric)
        raw = self._chat(SCORING_SYSTEM_PROMPT, user_prompt)
        payload = extract_json_object(raw)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return parse_score_result_payload(
            payload=payload,
            dialog=dialog,
            provider_name=self.name,
            model_name=self.model,
            rubric=rubric,
            raw_response=raw,
            latency_ms=latency_ms,
        )
