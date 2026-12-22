"""OpenAI / OpenAI-compatible structured JSON scoring provider."""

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


class OpenAIScoringProvider(ScoringProvider):
    """Calls any OpenAI-compatible `/chat/completions` endpoint for dialog scoring."""

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        timeout: float = 60.0,
    ) -> None:
        self.name = "openai"
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = (
            base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    def _chat_completion(self, system_prompt: str, user_prompt: str) -> str:
        if not self.api_key:
            raise ValueError(
                "OPENAI_API_KEY is not set. Export OPENAI_API_KEY or pass api_key=..."
            )
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        response = post_json(url, payload, headers=headers, timeout=self.timeout)
        return response["choices"][0]["message"]["content"]

    def generate_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        raw = self._chat_completion(system_prompt, user_prompt)
        return extract_json_object(raw)

    def score_dialog(
        self,
        dialog: Dialog,
        rubric: Mapping[DimensionName, RubricCriterion] = DEFAULT_RUBRIC,
    ) -> ScoreResult:
        t0 = time.perf_counter()
        user_prompt = build_scoring_user_prompt(dialog, rubric)
        raw = self._chat_completion(SCORING_SYSTEM_PROMPT, user_prompt)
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
