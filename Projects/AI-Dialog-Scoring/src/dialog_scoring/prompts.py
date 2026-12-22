"""Prompt templates for LLM-based dialog scoring and LLM-as-a-judge evals."""

from __future__ import annotations

import json
from typing import Mapping

from .rubric import DEFAULT_RUBRIC, format_rubric_for_prompt
from .schemas import Dialog, DimensionName, RubricCriterion, ScoreResult


SCORING_SYSTEM_PROMPT = """You are an expert Customer Support QA Analyst.
Evaluate the human-agent dialog strictly against the provided weighted rubric.

Rules:
1. Score every rubric dimension with an integer from 1 to 5.
2. Provide concise, specific reasons referencing concrete agent behaviors and turn numbers.
3. For every dimension, include 1 to 3 verbatim `evidence` quotes copied EXACTLY from the dialog transcript, with accurate `turn_index` and `speaker` ("customer", "agent", or "system"). Never fabricate quotes.
4. Keep reasons logically consistent with the numeric score (do not praise a failing score or criticize a 5/5 score without explanation).
5. Flag severe issues in `critical_flags` (e.g., "requested_cvv", "requested_password", "hostile_language", "wrong_refund_policy", "premature_closure").
6. Return ONLY a single valid JSON object matching the requested schema (no markdown fences or extra commentary).
"""

JUDGE_SYSTEM_PROMPT = """You are a senior QA Evaluation Judge auditing an AI-generated dialog scorecard.
Your job is NOT to re-score the dialog from scratch, but to evaluate the QUALITY of the AI's scores and reasons given the original transcript.

Rate each criterion from 1 to 5:
- `grounding`: Are the quoted evidence snippets verbatim and accurate to the turn_index and speaker?
- `score_alignment`: Do the numeric dimension scores and overall score logically match the AI's written reasons and the transcript?
- `completeness`: Do the reasons cover all five rubric dimensions (accuracy, resolution, empathy, clarity, compliance) and note key issues/strengths?
- `actionability`: Are the reasons and improvement suggestions concrete, specific, and useful for coaching the agent?
- `conciseness`: Are the rationales clear, focused, and free of filler or contradiction?

Return ONLY a single valid JSON object matching the requested schema.
"""


def build_scoring_user_prompt(
    dialog: Dialog,
    rubric: Mapping[DimensionName, RubricCriterion] = DEFAULT_RUBRIC,
) -> str:
    """Build the user prompt instructing an LLM to score a dialog as JSON."""
    rubric_text = format_rubric_for_prompt(rubric)
    dims = [d.value for d in rubric.keys()]
    output_schema = {
        "dimension_scores": {
            dim: {
                "score": "int (1-5)",
                "reason": "specific rationale tied to rubric and turns",
                "confidence": "float (0.0-1.0)",
                "evidence": [
                    {
                        "turn_index": 0,
                        "speaker": "agent",
                        "quote": "exact verbatim substring from that turn",
                    }
                ],
            }
            for dim in dims
        },
        "overall_reason": "2-3 sentence synthesis covering the key drivers across all dimensions",
        "strengths": ["specific strength referencing a turn or behavior"],
        "improvements": ["concrete coaching suggestion referencing a turn or gap"],
        "critical_flags": ["optional short snake_case flag if a severe issue occurred"],
    }

    return (
        f"## Rubric\n{rubric_text}\n\n"
        f"## Dialog Metadata\n"
        f"- dialog_id: {dialog.dialog_id}\n"
        f"- channel: {dialog.channel}\n"
        f"- topic: {dialog.topic or 'general'}\n\n"
        f"## Transcript\n{dialog.format_transcript()}\n\n"
        f"## Required JSON Output Schema\n"
        f"{json.dumps(output_schema, indent=2)}"
    )


def build_judge_user_prompt(
    dialog: Dialog,
    score_result: ScoreResult,
) -> str:
    """Build the user prompt instructing an LLM judge to audit an AI scorecard."""
    scorecard_payload = {
        "overall_score_1_5": score_result.overall_score_1_5,
        "overall_score_100": score_result.overall_score_100,
        "overall_reason": score_result.overall_reason,
        "strengths": score_result.strengths,
        "improvements": score_result.improvements,
        "critical_flags": score_result.critical_flags,
        "dimension_scores": {
            dim.value: {
                "score": ds.score,
                "reason": ds.reason,
                "evidence": [e.model_dump() for e in ds.evidence],
            }
            for dim, ds in score_result.dimension_scores.items()
        },
    }
    output_schema = {
        "grounding": {"score": "int (1-5)", "reason": "brief critique"},
        "score_alignment": {"score": "int (1-5)", "reason": "brief critique"},
        "completeness": {"score": "int (1-5)", "reason": "brief critique"},
        "actionability": {"score": "int (1-5)", "reason": "brief critique"},
        "conciseness": {"score": "int (1-5)", "reason": "brief critique"},
        "critique": "1-2 sentence overall evaluation of the AI scorecard",
    }

    return (
        f"## Original Transcript\n{dialog.format_transcript()}\n\n"
        f"## AI Scorecard Under Review\n{json.dumps(scorecard_payload, indent=2)}\n\n"
        f"## Required JSON Output Schema\n{json.dumps(output_schema, indent=2)}"
    )
