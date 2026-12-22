"""Core Pydantic schemas for dialog scoring and evaluation."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DimensionName(str, Enum):
    """Standard QA scorecard dimensions for human-agent dialogs."""

    ACCURACY = "accuracy"
    RESOLUTION = "resolution"
    EMPATHY = "empathy"
    CLARITY = "clarity"
    COMPLIANCE = "compliance"


SpeakerRole = Literal["customer", "agent", "system"]


class Turn(BaseModel):
    """A single utterance in a human-agent conversation."""

    model_config = ConfigDict(extra="ignore")

    turn_index: int = Field(..., ge=0, description="Zero-based index of the turn.")
    speaker: SpeakerRole = Field(..., description="Role of the speaker.")
    text: str = Field(..., min_length=1, description="Utterance text.")
    timestamp: Optional[str] = Field(
        default=None, description="Optional ISO timestamp or offset."
    )


class Dialog(BaseModel):
    """A complete multi-turn human-agent conversation."""

    model_config = ConfigDict(extra="ignore")

    dialog_id: str = Field(..., min_length=1)
    channel: str = Field(default="chat", description="e.g. chat, voice, email.")
    topic: Optional[str] = Field(default=None, description="Optional issue category.")
    turns: List[Turn] = Field(..., min_length=1)
    metadata: Dict[str, object] = Field(default_factory=dict)

    @field_validator("turns")
    @classmethod
    def ensure_ordered_unique_turns(cls, turns: List[Turn]) -> List[Turn]:
        indices = [t.turn_index for t in turns]
        if len(indices) != len(set(indices)):
            raise ValueError("turn_index values must be unique within a dialog.")
        return sorted(turns, key=lambda t: t.turn_index)

    def format_transcript(self) -> str:
        """Render the dialog as a numbered transcript for prompts and reports."""
        return "\n".join(
            f"[Turn {t.turn_index}] {t.speaker.upper()}: {t.text}"
            for t in self.turns
        )

    def get_turn(self, turn_index: int) -> Optional[Turn]:
        for turn in self.turns:
            if turn.turn_index == turn_index:
                return turn
        return None


class RubricCriterion(BaseModel):
    """Definition and anchor guide for a single weighted rubric dimension."""

    name: DimensionName
    display_name: str
    weight: float = Field(..., gt=0.0, le=1.0)
    description: str
    anchors: Dict[int, str] = Field(
        ..., description="Scoring anchor descriptions keyed by integer 1..5."
    )
    key_signals: List[str] = Field(
        default_factory=list,
        description="Keywords/concepts expected in rationales evaluating this dimension.",
    )
    critical_failure_triggers: List[str] = Field(
        default_factory=list,
        description="Severe failures that cap this dimension at 1.",
    )

    @field_validator("anchors")
    @classmethod
    def validate_anchors(cls, anchors: Dict[int, str]) -> Dict[int, str]:
        expected = {1, 2, 3, 4, 5}
        if set(anchors.keys()) != expected:
            raise ValueError(f"anchors must define scores 1..5, got {sorted(anchors)}")
        return anchors


class EvidenceQuote(BaseModel):
    """Verbatim quote pointing to a specific turn supporting a score."""

    turn_index: int = Field(..., ge=0)
    speaker: SpeakerRole
    quote: str = Field(..., min_length=1)


class DimensionScore(BaseModel):
    """Score, rationale, and verbatim evidence for one rubric dimension."""

    dimension: DimensionName
    score: int = Field(..., ge=1, le=5)
    reason: str = Field(..., min_length=1)
    evidence: List[EvidenceQuote] = Field(default_factory=list)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class ScoreResult(BaseModel):
    """Full AI scoring output for a single dialog."""

    dialog_id: str
    provider: str
    model: str
    dimension_scores: Dict[DimensionName, DimensionScore]
    overall_score_1_5: float = Field(..., ge=1.0, le=5.0)
    overall_score_100: float = Field(..., ge=0.0, le=100.0)
    overall_reason: str = Field(..., min_length=1)
    strengths: List[str] = Field(default_factory=list)
    improvements: List[str] = Field(default_factory=list)
    critical_flags: List[str] = Field(default_factory=list)
    latency_ms: Optional[float] = Field(default=None, ge=0.0)
    raw_response: Optional[str] = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def validate_dimensions_present(self) -> "ScoreResult":
        if not self.dimension_scores:
            raise ValueError("dimension_scores must not be empty.")
        return self


class HumanLabel(BaseModel):
    """Human QA ground-truth annotation for a golden dialog."""

    dimension_scores: Dict[DimensionName, int]
    overall_score_100: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    overall_reason: str = Field(..., min_length=1)
    expected_flags: List[str] = Field(default_factory=list)
    expected_key_points: List[str] = Field(default_factory=list)

    @field_validator("dimension_scores")
    @classmethod
    def validate_score_bounds(
        cls, scores: Dict[DimensionName, int]
    ) -> Dict[DimensionName, int]:
        for dim, val in scores.items():
            if not (1 <= val <= 5):
                raise ValueError(f"Score for {dim} must be in 1..5, got {val}")
        return scores


class GoldenExample(BaseModel):
    """A dialog paired with its human ground-truth QA label."""

    dialog: Dialog
    human_label: HumanLabel
    tags: List[str] = Field(default_factory=list)


class DimensionMetricSummary(BaseModel):
    """Agreement and error metrics between AI and human scores."""

    name: str
    count: int
    mae: float
    rmse: float
    bias: float = Field(..., description="Mean signed error (AI - human).")
    exact_match_rate: Optional[float] = None
    within_one_rate: Optional[float] = None
    pearson_r: Optional[float] = None
    spearman_rho: Optional[float] = None
    qwk: Optional[float] = Field(
        default=None, description="Quadratic Weighted Kappa for ordinal 1..5 scores."
    )


class ScoreEvalSummary(BaseModel):
    """Aggregate score evaluation metrics across a dataset."""

    num_examples: int
    overall_100: DimensionMetricSummary
    overall_1_5: DimensionMetricSummary
    per_dimension: Dict[DimensionName, DimensionMetricSummary]
    mean_dimension_mae: float
    mean_dimension_qwk: Optional[float] = None
    flag_recall: Optional[float] = None
    flag_precision: Optional[float] = None


class QuoteCheckDetail(BaseModel):
    """Verification outcome for a single evidence quote."""

    dimension: DimensionName
    turn_index: int
    speaker: SpeakerRole
    quote: str
    turn_exists: bool
    speaker_matches: bool
    text_found: bool
    match_type: Literal["exact", "normalized", "fuzzy", "missing"]
    similarity: float = Field(..., ge=0.0, le=1.0)


class ReasonEvalResult(BaseModel):
    """Automated reason-quality evaluation for a single ScoreResult."""

    dialog_id: str
    evidence_grounding_rate: float = Field(..., ge=0.0, le=1.0)
    total_quotes: int
    grounded_quotes: int
    speaker_mismatch_count: int
    score_reason_consistency: float = Field(..., ge=0.0, le=1.0)
    rubric_coverage_rate: float = Field(..., ge=0.0, le=1.0)
    specificity_score: float = Field(..., ge=0.0, le=1.0)
    actionability_score: float = Field(..., ge=0.0, le=1.0)
    overall_reason_quality: float = Field(..., ge=0.0, le=1.0)
    consistency_violations: List[str] = Field(default_factory=list)
    missing_rubric_dimensions: List[DimensionName] = Field(default_factory=list)
    quote_checks: List[QuoteCheckDetail] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class JudgeCriterionScore(BaseModel):
    """A single judge criterion rating (1..5) with brief critique."""

    criterion: str
    score: int = Field(..., ge=1, le=5)
    reason: str


class JudgeResult(BaseModel):
    """Judge critique of an AI score + rationale (heuristic or LLM-as-a-judge)."""

    dialog_id: str
    judge_provider: str
    judge_model: str
    grounding: JudgeCriterionScore
    score_alignment: JudgeCriterionScore
    completeness: JudgeCriterionScore
    actionability: JudgeCriterionScore
    conciseness: JudgeCriterionScore
    overall_judge_score: float = Field(..., ge=1.0, le=5.0)
    verdict: Literal["pass", "borderline", "fail"]
    critique: str


class ExampleEvalRecord(BaseModel):
    """Combined per-dialog record for error analysis and reporting."""

    dialog_id: str
    tags: List[str] = Field(default_factory=list)
    ai_overall_100: float
    human_overall_100: float
    overall_abs_error_100: float
    dimension_errors: Dict[DimensionName, int] = Field(
        default_factory=dict, description="AI - Human error per dimension."
    )
    score_result: ScoreResult
    human_label: HumanLabel
    reason_eval: ReasonEvalResult
    judge_result: Optional[JudgeResult] = None


class EvalReport(BaseModel):
    """Top-level evaluation report combining score, reason, and judge metrics."""

    provider: str
    model: str
    judge_provider: Optional[str] = None
    judge_model: Optional[str] = None
    rubric_name: str
    score_metrics: ScoreEvalSummary
    mean_evidence_grounding: float
    mean_score_reason_consistency: float
    mean_rubric_coverage: float
    mean_specificity: float
    mean_actionability: float
    mean_overall_reason_quality: float
    mean_judge_score: Optional[float] = None
    judge_pass_rate: Optional[float] = None
    repeatability_max_diff_100: Optional[float] = None
    examples: List[ExampleEvalRecord] = Field(default_factory=list)
    worst_examples: List[str] = Field(
        default_factory=list,
        description="dialog_ids ranked by largest overall score error.",
    )
