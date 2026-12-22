"""Abstract provider interfaces and shared JSON parsing utilities."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Dict, Mapping, Optional

from ..rubric import DEFAULT_RUBRIC, compute_weighted_overall
from ..schemas import (
    Dialog,
    DimensionName,
    DimensionScore,
    EvidenceQuote,
    RubricCriterion,
    ScoreResult,
)


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Extract and parse a JSON object from raw LLM output text."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Could not locate JSON object in LLM response: {text[:240]!r}")
        parsed = json.loads(match.group(0))

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from LLM, got {type(parsed).__name__}")
    return parsed


def post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    """Send a JSON POST request using Python stdlib urllib."""
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} calling {url}: {detail[:500]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach {url}: {exc.reason}") from exc


def parse_score_result_payload(
    payload: Dict[str, Any],
    dialog: Dialog,
    provider_name: str,
    model_name: str,
    rubric: Mapping[DimensionName, RubricCriterion] = DEFAULT_RUBRIC,
    raw_response: Optional[str] = None,
    latency_ms: Optional[float] = None,
) -> ScoreResult:
    """Validate and reconcile an LLM JSON scoring payload into a ScoreResult."""
    raw_dims = payload.get("dimension_scores")
    if not isinstance(raw_dims, dict):
        raise ValueError("LLM payload missing 'dimension_scores' object.")

    dimension_scores: Dict[DimensionName, DimensionScore] = {}
    for dim in rubric.keys():
        entry = raw_dims.get(dim.value)
        if entry is None:
            raise ValueError(f"LLM payload missing dimension '{dim.value}'.")
        score_val = max(1, min(5, int(round(float(entry["score"])))))
        evidence_items: list[EvidenceQuote] = []
        for ev in entry.get("evidence", []) or []:
            if not isinstance(ev, dict) or not ev.get("quote"):
                continue
            speaker = str(ev.get("speaker", "agent")).lower()
            if speaker not in {"customer", "agent", "system"}:
                speaker = "agent"
            evidence_items.append(
                EvidenceQuote(
                    turn_index=max(0, int(ev.get("turn_index", 0))),
                    speaker=speaker,  # type: ignore[arg-type]
                    quote=str(ev["quote"]).strip(),
                )
            )
        confidence = float(entry.get("confidence", 0.8))
        confidence = max(0.0, min(1.0, confidence))
        dimension_scores[dim] = DimensionScore(
            dimension=dim,
            score=score_val,
            reason=str(entry.get("reason", "")).strip()
            or f"Evaluated {dim.value} as {score_val}/5.",
            evidence=evidence_items,
            confidence=confidence,
        )

    overall_1_5, overall_100 = compute_weighted_overall(dimension_scores, rubric)
    overall_reason = str(payload.get("overall_reason", "")).strip()
    if not overall_reason:
        overall_reason = (
            f"Weighted QA score is {overall_100:.1f}/100 ({overall_1_5:.2f}/5) "
            f"across accuracy, resolution, empathy, clarity, and compliance."
        )

    return ScoreResult(
        dialog_id=dialog.dialog_id,
        provider=provider_name,
        model=model_name,
        dimension_scores=dimension_scores,
        overall_score_1_5=overall_1_5,
        overall_score_100=overall_100,
        overall_reason=overall_reason,
        strengths=[str(s).strip() for s in payload.get("strengths", []) if str(s).strip()],
        improvements=[
            str(s).strip() for s in payload.get("improvements", []) if str(s).strip()
        ],
        critical_flags=[
            str(f).strip() for f in payload.get("critical_flags", []) if str(f).strip()
        ],
        latency_ms=latency_ms,
        raw_response=raw_response,
    )


class ScoringProvider(ABC):
    """Abstract base class for dialog scoring backends."""

    name: str
    model: str

    @abstractmethod
    def score_dialog(
        self,
        dialog: Dialog,
        rubric: Mapping[DimensionName, RubricCriterion] = DEFAULT_RUBRIC,
    ) -> ScoreResult:
        """Score a human-agent dialog against the given rubric."""

    def generate_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        """Optional helper for LLM-backed providers to support LLM-as-a-judge."""
        raise NotImplementedError(
            f"Provider '{self.name}' does not support generic JSON generation."
        )
