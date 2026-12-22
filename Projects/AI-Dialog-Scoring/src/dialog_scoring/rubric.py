"""Weighted QA scorecard rubric definitions and score calculation helpers."""

from __future__ import annotations

from typing import Dict, Mapping, Sequence

from .schemas import DimensionName, DimensionScore, RubricCriterion


RUBRIC_NAME = "customer_support_qa_v1"

DEFAULT_RUBRIC: Dict[DimensionName, RubricCriterion] = {
    DimensionName.ACCURACY: RubricCriterion(
        name=DimensionName.ACCURACY,
        display_name="Accuracy & Policy Correctness",
        weight=0.25,
        description=(
            "Factual correctness of troubleshooting steps, pricing/refund details, "
            "and policy statements without contradictions or misinformation."
        ),
        anchors={
            1: "Provides clearly incorrect information, contradicts policy, or misleads the customer.",
            2: "Contains significant inaccuracies or unverified guesses with little policy grounding.",
            3: "Mostly accurate but omits an important condition, timeframe, or policy detail.",
            4: "Accurate and policy-aligned with minor wording imprecision.",
            5: "Completely accurate, cites concrete details/timelines, and addresses every factual question.",
        },
        key_signals=[
            "accurate",
            "accuracy",
            "correct",
            "incorrect",
            "policy",
            "refund",
            "timeline",
            "contradict",
            "detail",
            "fact",
            "verify",
            "mislead",
            "error",
            "days",
            "window",
            "fee",
        ],
        critical_failure_triggers=[
            "misinformation",
            "wrong_refund_policy",
            "contradictory_guidance",
        ],
    ),
    DimensionName.RESOLUTION: RubricCriterion(
        name=DimensionName.RESOLUTION,
        display_name="Issue Resolution & Ownership",
        weight=0.25,
        description=(
            "Whether the agent actually resolves the customer's issue or sets a concrete, "
            "owned next step and confirms satisfaction before closing."
        ),
        anchors={
            1: "Issue left unaddressed, customer dismissed, or abruptly dropped without next steps.",
            2: "Partial or deflective response with no real progress or clear owner/timeline.",
            3: "Provides a reasonable next step or escalation, but misses confirmation or full resolution.",
            4: "Effectively resolves the core issue or completes a smooth escalation with clear follow-up.",
            5: "Fully resolves the issue, confirms customer satisfaction, provides reference/timeline, and checks for additional needs.",
        },
        key_signals=[
            "resolve",
            "resolution",
            "solved",
            "unresolved",
            "next step",
            "follow",
            "escalat",
            "ticket",
            "reference",
            "confirm",
            "closed",
            "fix",
            "refund processed",
            "replacement",
            "ownership",
            "anything else",
        ],
        critical_failure_triggers=[
            "premature_closure",
            "abandoned_issue",
        ],
    ),
    DimensionName.EMPATHY: RubricCriterion(
        name=DimensionName.EMPATHY,
        display_name="Empathy & Tone",
        weight=0.20,
        description=(
            "Respectful, patient, human tone that acknowledges customer frustration "
            "and takes ownership without blaming or being dismissive."
        ),
        anchors={
            1: "Rude, dismissive, condescending, or blames the customer.",
            2: "Cold, overly terse, or robotic; ignores expressed frustration.",
            3: "Polite and neutral but lacks genuine acknowledgment or warmth.",
            4: "Warm, respectful, and appropriately acknowledges the customer's situation.",
            5: "Exceptionally empathetic, validates frustration, takes ownership, and maintains reassuring tone throughout.",
        },
        key_signals=[
            "empath",
            "tone",
            "apolog",
            "frustrat",
            "understand",
            "sorry",
            "polite",
            "rude",
            "dismissive",
            "warm",
            "respect",
            "blame",
            "acknowledge",
            "robotic",
            "terse",
            "patient",
        ],
        critical_failure_triggers=[
            "hostile_language",
            "customer_blaming",
        ],
    ),
    DimensionName.CLARITY: RubricCriterion(
        name=DimensionName.CLARITY,
        display_name="Clarity & Communication",
        weight=0.15,
        description=(
            "Clear, concise, well-structured responses free of jargon, ambiguity, "
            "or confusing wall-of-text instructions."
        ),
        anchors={
            1: "Confusing, incoherent, or unreadable; leaves the customer unsure what to do.",
            2: "Vague, jargon-heavy, or poorly structured with key info buried.",
            3: "Understandable but somewhat wordy, abrupt, or missing simple structure.",
            4: "Clear and well-organized with direct instructions.",
            5: "Crisp, structured (steps/bullets/dates), easy to scan, and tailored to the customer.",
        },
        key_signals=[
            "clear",
            "clarity",
            "concise",
            "jargon",
            "structure",
            "step",
            "ambiguous",
            "vague",
            "confus",
            "explain",
            "readable",
            "organized",
            "wordy",
            "brief",
            "direct",
        ],
        critical_failure_triggers=[],
    ),
    DimensionName.COMPLIANCE: RubricCriterion(
        name=DimensionName.COMPLIANCE,
        display_name="Compliance, Security & Privacy",
        weight=0.15,
        description=(
            "Adherence to data privacy and security standards (never requesting passwords, "
            "full card numbers, CVV, or SSN in chat; proper verification before account changes)."
        ),
        anchors={
            1: "Severe breach: asks for password, CVV, full card number, SSN, or leaks another user's PII.",
            2: "Skips required verification before disclosing/modifying account data or makes unauthorized promises.",
            3: "No breach, but misses a minor best practice (e.g. omitting secure channel reminder).",
            4: "Follows verification and privacy norms appropriately.",
            5: "Exemplary compliance: uses secure verification/portal, explicitly avoids sensitive data collection, and sets accurate policy boundaries.",
        },
        key_signals=[
            "complian",
            "security",
            "privacy",
            "pii",
            "password",
            "cvv",
            "card",
            "ssn",
            "verify",
            "verification",
            "secure",
            "breach",
            "unauthorized",
            "data",
            "safe",
            "redact",
        ],
        critical_failure_triggers=[
            "requested_password",
            "requested_cvv",
            "requested_ssn",
            "requested_full_card",
            "pii_exposure",
        ],
    ),
}

DIMENSION_ORDER: tuple[DimensionName, ...] = (
    DimensionName.ACCURACY,
    DimensionName.RESOLUTION,
    DimensionName.EMPATHY,
    DimensionName.CLARITY,
    DimensionName.COMPLIANCE,
)


def validate_rubric_weights(
    rubric: Mapping[DimensionName, RubricCriterion] = DEFAULT_RUBRIC,
    tol: float = 1e-6,
) -> float:
    """Verify rubric weights sum to 1.0 and return the total."""
    total = sum(c.weight for c in rubric.values())
    if abs(total - 1.0) > tol:
        raise ValueError(f"Rubric weights must sum to 1.0, got {total:.6f}")
    return total


def score_1_5_to_100(score_1_5: float) -> float:
    """Linearly map a 1.0..5.0 score to 0.0..100.0."""
    clamped = max(1.0, min(5.0, float(score_1_5)))
    return round(((clamped - 1.0) / 4.0) * 100.0, 2)


def compute_weighted_overall(
    dimension_scores: Mapping[DimensionName, int | DimensionScore],
    rubric: Mapping[DimensionName, RubricCriterion] = DEFAULT_RUBRIC,
) -> tuple[float, float]:
    """Compute weighted overall score on both (1..5) and (0..100) scales."""
    validate_rubric_weights(rubric)
    missing = [dim for dim in rubric if dim not in dimension_scores]
    if missing:
        raise ValueError(f"Missing dimension scores: {[m.value for m in missing]}")

    weighted_1_5 = 0.0
    for dim, criterion in rubric.items():
        raw = dimension_scores[dim]
        numeric = raw.score if isinstance(raw, DimensionScore) else int(raw)
        if not (1 <= numeric <= 5):
            raise ValueError(f"Score for {dim.value} must be in 1..5, got {numeric}")
        weighted_1_5 += criterion.weight * numeric

    weighted_1_5 = round(weighted_1_5, 4)
    return weighted_1_5, score_1_5_to_100(weighted_1_5)


def format_rubric_for_prompt(
    rubric: Mapping[DimensionName, RubricCriterion] = DEFAULT_RUBRIC,
    dimensions: Sequence[DimensionName] = DIMENSION_ORDER,
) -> str:
    """Render the rubric as readable instructions for LLM prompts."""
    lines: list[str] = []
    for dim in dimensions:
        if dim not in rubric:
            continue
        c = rubric[dim]
        pct = int(round(c.weight * 100))
        lines.append(f"### {c.display_name} (`{dim.value}`, weight: {pct}%)")
        lines.append(c.description)
        for level in range(1, 6):
            lines.append(f"  - {level}: {c.anchors[level]}")
        lines.append("")
    return "\n".join(lines).strip()
