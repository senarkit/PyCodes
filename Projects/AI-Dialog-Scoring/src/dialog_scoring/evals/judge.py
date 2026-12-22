"""Pluggable Judge auditing AI score + rationale quality (heuristic or LLM-as-a-judge)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Mapping, Optional

from ..prompts import JUDGE_SYSTEM_PROMPT, build_judge_user_prompt
from ..providers.base import ScoringProvider
from ..rubric import DEFAULT_RUBRIC
from ..schemas import (
    Dialog,
    DimensionName,
    JudgeCriterionScore,
    JudgeResult,
    ReasonEvalResult,
    RubricCriterion,
    ScoreResult,
)
from .reason_evals import evaluate_reason


def _rate_to_1_5(value_0_1: float) -> int:
    if value_0_1 >= 0.92:
        return 5
    if value_0_1 >= 0.78:
        return 4
    if value_0_1 >= 0.60:
        return 3
    if value_0_1 >= 0.40:
        return 2
    return 1


def _verdict(avg_score: float, min_score: int) -> str:
    if avg_score >= 4.0 and min_score >= 3:
        return "pass"
    if avg_score >= 3.0 and min_score >= 2:
        return "borderline"
    return "fail"


class BaseReasonJudge(ABC):
    """Abstract judge interface that critiques an AI ScoreResult."""

    provider_name: str
    model_name: str

    @abstractmethod
    def judge(
        self,
        dialog: Dialog,
        score_result: ScoreResult,
        reason_eval: Optional[ReasonEvalResult] = None,
    ) -> JudgeResult:
        """Audit the AI's scorecard and return structured 1..5 judge ratings."""


class HeuristicReasonJudge(BaseReasonJudge):
    """Deterministic local judge built on automated reason verification signals."""

    def __init__(
        self,
        rubric: Mapping[DimensionName, RubricCriterion] = DEFAULT_RUBRIC,
    ) -> None:
        self.provider_name = "heuristic-judge"
        self.model_name = "rule-judge-v1"
        self.rubric = rubric

    def judge(
        self,
        dialog: Dialog,
        score_result: ScoreResult,
        reason_eval: Optional[ReasonEvalResult] = None,
    ) -> JudgeResult:
        reval = reason_eval or evaluate_reason(dialog, score_result, self.rubric)

        grounding_score = _rate_to_1_5(reval.evidence_grounding_rate)
        alignment_score = _rate_to_1_5(reval.score_reason_consistency)
        completeness_score = _rate_to_1_5(reval.rubric_coverage_rate)
        actionability_score = _rate_to_1_5(
            0.5 * reval.actionability_score + 0.5 * reval.specificity_score
        )

        word_counts = [
            len(ds.reason.split()) for ds in score_result.dimension_scores.values()
        ]
        avg_words = sum(word_counts) / max(1, len(word_counts))
        if 8 <= avg_words <= 45:
            concise_score = 5
            concise_reason = f"Average dimension rationale is crisp ({avg_words:.1f} words)."
        elif 6 <= avg_words <= 70:
            concise_score = 4
            concise_reason = f"Rationale length is reasonable ({avg_words:.1f} words avg)."
        elif avg_words < 6:
            concise_score = 2
            concise_reason = f"Rationales are too terse ({avg_words:.1f} words avg)."
        else:
            concise_score = 3
            concise_reason = f"Rationales are somewhat verbose ({avg_words:.1f} words avg)."

        scores = [
            grounding_score,
            alignment_score,
            completeness_score,
            actionability_score,
            concise_score,
        ]
        avg = round(sum(scores) / len(scores), 2)
        verdict = _verdict(avg, min(scores))

        critique_parts = []
        if verdict == "pass":
            critique_parts.append("Scorecard is well-grounded, consistent, and coaching-ready.")
        else:
            critique_parts.append("Scorecard has gaps that reduce audit trustworthiness.")
        if reval.notes:
            critique_parts.append(" ".join(reval.notes))

        return JudgeResult(
            dialog_id=dialog.dialog_id,
            judge_provider=self.provider_name,
            judge_model=self.model_name,
            grounding=JudgeCriterionScore(
                criterion="grounding",
                score=grounding_score,
                reason=(
                    f"{reval.grounded_quotes}/{reval.total_quotes} evidence quotes verified "
                    f"verbatim/normalized with matching speaker."
                ),
            ),
            score_alignment=JudgeCriterionScore(
                criterion="score_alignment",
                score=alignment_score,
                reason=(
                    "No numeric-vs-rationale contradictions detected."
                    if not reval.consistency_violations
                    else "; ".join(reval.consistency_violations)
                ),
            ),
            completeness=JudgeCriterionScore(
                criterion="completeness",
                score=completeness_score,
                reason=(
                    f"Rubric coverage is {reval.rubric_coverage_rate * 100:.0f}% "
                    + (
                        "across all dimensions."
                        if not reval.missing_rubric_dimensions
                        else f"(partial/missing: {', '.join(d.value for d in reval.missing_rubric_dimensions)})."
                    )
                ),
            ),
            actionability=JudgeCriterionScore(
                criterion="actionability",
                score=actionability_score,
                reason=(
                    f"Specificity {reval.specificity_score:.2f} and actionability "
                    f"{reval.actionability_score:.2f} based on turn citations and coaching notes."
                ),
            ),
            conciseness=JudgeCriterionScore(
                criterion="conciseness",
                score=concise_score,
                reason=concise_reason,
            ),
            overall_judge_score=avg,
            verdict=verdict,  # type: ignore[arg-type]
            critique=" ".join(critique_parts),
        )


class LLMReasonJudge(BaseReasonJudge):
    """LLM-as-a-judge auditing AI scorecards using any LLM-backed ScoringProvider."""

    def __init__(self, provider: ScoringProvider) -> None:
        self.provider = provider
        self.provider_name = f"{provider.name}-judge"
        self.model_name = provider.model

    def judge(
        self,
        dialog: Dialog,
        score_result: ScoreResult,
        reason_eval: Optional[ReasonEvalResult] = None,
    ) -> JudgeResult:
        user_prompt = build_judge_user_prompt(dialog, score_result)
        payload = self.provider.generate_json(JUDGE_SYSTEM_PROMPT, user_prompt)

        def _parse_crit(name: str) -> JudgeCriterionScore:
            entry = payload.get(name, {})
            val = max(1, min(5, int(round(float(entry.get("score", 3))))))
            return JudgeCriterionScore(
                criterion=name,
                score=val,
                reason=str(entry.get("reason", "No critique provided.")).strip(),
            )

        grounding = _parse_crit("grounding")
        score_alignment = _parse_crit("score_alignment")
        completeness = _parse_crit("completeness")
        actionability = _parse_crit("actionability")
        conciseness = _parse_crit("conciseness")

        vals = [
            grounding.score,
            score_alignment.score,
            completeness.score,
            actionability.score,
            conciseness.score,
        ]
        avg = round(sum(vals) / len(vals), 2)
        verdict = _verdict(avg, min(vals))
        return JudgeResult(
            dialog_id=dialog.dialog_id,
            judge_provider=self.provider_name,
            judge_model=self.model_name,
            grounding=grounding,
            score_alignment=score_alignment,
            completeness=completeness,
            actionability=actionability,
            conciseness=conciseness,
            overall_judge_score=avg,
            verdict=verdict,  # type: ignore[arg-type]
            critique=str(payload.get("critique", "")).strip()
            or f"LLM judge verdict: {verdict} ({avg}/5).",
        )
