"""Google Gemini REST API structured JSON scoring provider."""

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


class GeminiScoringProvider(ScoringProvider):
    """Calls Gemini's `generateContent` REST endpoint with JSON output mode."""

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        timeout: float = 60.0,
    ) -> None:
        self.name = "gemini"
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.base_url = (
            base_url
            or os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")
        ).rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    def _generate_content(self, system_prompt: str, user_prompt: str) -> str:
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Export GEMINI_API_KEY or pass api_key=..."
            )
        url = f"{self.base_url}/models/{self.model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "responseMimeType": "application/json",
            },
        }
        headers = {"x-goog-api-key": self.api_key}
        response = post_json(url, payload, headers=headers, timeout=self.timeout)
        candidates = response.get("candidates", [])
        if not candidates:
            raise ValueError(f"Gemini returned no candidates: {response}")
        return candidates[0]["content"]["parts"][0]["text"]

    def generate_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        raw = self._generate_content(system_prompt, user_prompt)
        return extract_json_object(raw)

    def score_dialog(
        self,
        dialog: Dialog,
        rubric: Mapping[DimensionName, RubricCriterion] = DEFAULT_RUBRIC,
    ) -> ScoreResult:
        t0 = time.perf_counter()
        user_prompt = build_scoring_user_prompt(dialog, rubric)
        raw = self._generate_content(SCORING_SYSTEM_PROMPT, user_prompt)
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
