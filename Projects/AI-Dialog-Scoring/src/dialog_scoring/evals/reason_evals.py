"""Automated evaluators for AI scoring rationales and verbatim evidence quotes."""

from __future__ import annotations

import difflib
import re
from typing import List, Mapping, Sequence, Tuple

from ..rubric import DEFAULT_RUBRIC
from ..schemas import (
    Dialog,
    DimensionName,
    DimensionScore,
    QuoteCheckDetail,
    ReasonEvalResult,
    RubricCriterion,
    ScoreResult,
)


# Cues strongly indicative of negative/failing vs positive/exemplary assessments
_NEGATIVE_REASON_PATTERNS = [
    r"\b(?:critical|severe)\s+(?:security|privacy|compliance)?\s*breach\b",
    r"\bincorrect\s+(?:info|information|policy|guidance)\b",
    r"\bmislead(?:ing|s)?\b",
    r"\bhostile\b",
    r"\bdismissive\b",
    r"\bblaming\b",
    r"\bdeflect(?:ed|s|ive)\b",
    r"\babandoned\b",
    r"\bfailed to resolve\b",
    r"\bconflicting timeframes\b",
    r"\bunresolved\b",
    r"\bshortcut detected\b",
    r"\bcold or robotic\b",
    r"\boverly terse\b",
    r"\brude\b",
]

_POSITIVE_REASON_PATTERNS = [
    r"\bexemplary\b",
    r"\bcompletely accurate\b",
    r"\bfully resolved\b",
    r"\bexceptionally empathetic\b",
    r"\bno (?:privacy/security )?compliance breach\b",
    r"\bfollows secure verification\b",
    r"\bmaintains warm, respectful tone\b",
    r"\bconcrete resolution action taken\b",
    r"\bdirect, actionable instructions\b",
    r"\bstructured step-by-step\b",
]

_ACTIONABLE_VERBS = [
    r"\bimprove\b",
    r"\badd\b",
    r"\buse\b",
    r"\bprovide\b",
    r"\bconfirm\b",
    r"\bescalat\w*\b",
    r"\bverify\b",
    r"\bavoid\b",
    r"\bclarify\b",
    r"\bpolish\b",
    r"\baddress\b",
    r"\bturn\s+\d+\b",
    r"\bfollow[- ]?up\b",
]


def _normalize_text(text: str) -> str:
    lowered = text.lower()
    lowered = re.sub(r"[^\w\s]", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def _best_substring_similarity(needle: str, haystack: str) -> float:
    """Compute highest similarity of `needle` against any window of `haystack`."""
    if not needle or not haystack:
        return 0.0
    if needle in haystack:
        return 1.0
    if len(haystack) <= len(needle) * 1.2:
        return difflib.SequenceMatcher(None, needle, haystack).ratio()

    n_words = needle.split()
    h_words = haystack.split()
    if not n_words or not h_words:
        return 0.0
    win = max(1, len(n_words))
    best = 0.0
    for i in range(0, max(1, len(h_words) - win + 1)):
        chunk = " ".join(h_words[i : i + win])
        ratio = difflib.SequenceMatcher(None, needle, chunk).ratio()
        if ratio > best:
            best = ratio
        if best >= 0.99:
            return best
    return best


def _is_negated(text: str, match_start: int) -> bool:
    """Return True if a short prefix immediately before match_start negates it."""
    prefix = text[max(0, match_start - 25) : match_start].lower()
    return bool(re.search(r"\b(?:no|not|never|without|free of|avoids?)\s+$", prefix))


def check_evidence_quote(
    dialog: Dialog,
    dimension: DimensionName,
    turn_index: int,
    speaker: str,
    quote: str,
    fuzzy_threshold: float = 0.80,
) -> QuoteCheckDetail:
    """Verify whether a quoted snippet actually appears in the referenced dialog turn."""
    turn = dialog.get_turn(turn_index)
    if turn is None:
        return QuoteCheckDetail(
            dimension=dimension,
            turn_index=turn_index,
            speaker=speaker,  # type: ignore[arg-type]
            quote=quote,
            turn_exists=False,
            speaker_matches=False,
            text_found=False,
            match_type="missing",
            similarity=0.0,
        )

    speaker_matches = turn.speaker == speaker
    if quote.strip() in turn.text:
        return QuoteCheckDetail(
            dimension=dimension,
            turn_index=turn_index,
            speaker=speaker,  # type: ignore[arg-type]
            quote=quote,
            turn_exists=True,
            speaker_matches=speaker_matches,
            text_found=True,
            match_type="exact",
            similarity=1.0,
        )

    norm_q = _normalize_text(quote)
    norm_t = _normalize_text(turn.text)
    if norm_q and norm_q in norm_t:
        return QuoteCheckDetail(
            dimension=dimension,
            turn_index=turn_index,
            speaker=speaker,  # type: ignore[arg-type]
            quote=quote,
            turn_exists=True,
            speaker_matches=speaker_matches,
            text_found=True,
            match_type="normalized",
            similarity=0.98,
        )

    sim = _best_substring_similarity(norm_q, norm_t)
    is_fuzzy = sim >= fuzzy_threshold
    return QuoteCheckDetail(
        dimension=dimension,
        turn_index=turn_index,
        speaker=speaker,  # type: ignore[arg-type]
        quote=quote,
        turn_exists=True,
        speaker_matches=speaker_matches,
        text_found=is_fuzzy,
        match_type="fuzzy" if is_fuzzy else "missing",
        similarity=round(sim, 4),
    )


def _check_score_reason_consistency(
    dim_scores: Mapping[DimensionName, DimensionScore],
    overall_score_100: float,
    overall_reason: str,
) -> Tuple[float, List[str]]:
    violations: List[str] = []
    checks = 0

    for dim, ds in dim_scores.items():
        checks += 1
        reason_lower = ds.reason.lower()
        neg_hits = []
        for pat in _NEGATIVE_REASON_PATTERNS:
            for m in re.finditer(pat, reason_lower):
                if not _is_negated(reason_lower, m.start()):
                    neg_hits.append(m.group(0))
        pos_hits = []
        for pat in _POSITIVE_REASON_PATTERNS:
            for m in re.finditer(pat, reason_lower):
                pos_hits.append(m.group(0))

        if ds.score >= 4 and neg_hits:
            violations.append(
                f"{dim.value}: high score ({ds.score}/5) conflicts with negative rationale phrase '{neg_hits[0]}'"
            )
        elif ds.score <= 2 and pos_hits and not neg_hits:
            violations.append(
                f"{dim.value}: low score ({ds.score}/5) conflicts with positive rationale phrase '{pos_hits[0]}'"
            )

    # Also check overall summary consistency
    checks += 1
    ov_lower = overall_reason.lower()
    if overall_score_100 >= 80 and re.search(
        r"\b(?:terrible|failing|severe breach|unacceptable)\b", ov_lower
    ):
        violations.append(
            f"overall: high score ({overall_score_100:.1f}/100) conflicts with negative overall wording"
        )
    elif overall_score_100 <= 35 and re.search(
        r"\b(?:excellent|exemplary|outstanding|flawless)\b", ov_lower
    ):
        violations.append(
            f"overall: low score ({overall_score_100:.1f}/100) conflicts with praise-heavy overall wording"
        )

    score = max(0.0, 1.0 - (len(violations) / max(1, checks)))
    return round(score, 4), violations


def _check_rubric_coverage(
    result: ScoreResult,
    rubric: Mapping[DimensionName, RubricCriterion],
) -> Tuple[float, List[DimensionName]]:
    covered = 0
    missing_dims: List[DimensionName] = []
    overall_lower = result.overall_reason.lower()

    for dim, criterion in rubric.items():
        ds = result.dimension_scores.get(dim)
        if ds is None:
            missing_dims.append(dim)
            continue
        reason_lower = ds.reason.lower()
        has_signal = any(sig.lower() in reason_lower for sig in criterion.key_signals)
        mentioned_in_overall = (
            dim.value in overall_lower
            or criterion.display_name.lower().split("&")[0].strip() in overall_lower
        )
        if has_signal and mentioned_in_overall:
            covered += 1
        elif has_signal:
            covered += 0.75
            missing_dims.append(dim)
        else:
            missing_dims.append(dim)

    rate = covered / max(1, len(rubric))
    return round(rate, 4), missing_dims


def _check_specificity(result: ScoreResult, dialog: Dialog) -> float:
    dim_scores = list(result.dimension_scores.values())
    if not dim_scores:
        return 0.0

    turn_ref_count = 0
    good_len_count = 0
    has_evidence_count = 0
    valid_indices = {t.turn_index for t in dialog.turns}

    for ds in dim_scores:
        refs = [int(n) for n in re.findall(r"\bturn\s+(\d+)\b", ds.reason, flags=re.I)]
        if any(r in valid_indices for r in refs) or any(
            e.turn_index in valid_indices for e in ds.evidence
        ):
            turn_ref_count += 1
        words = len(ds.reason.split())
        if 7 <= words <= 80:
            good_len_count += 1
        if ds.evidence:
            has_evidence_count += 1

    n = len(dim_scores)
    return round(
        0.40 * (turn_ref_count / n)
        + 0.30 * (good_len_count / n)
        + 0.30 * (has_evidence_count / n),
        4,
    )


def _check_actionability(result: ScoreResult) -> float:
    low_dims = [ds for ds in result.dimension_scores.values() if ds.score <= 2]
    high_dims = [ds for ds in result.dimension_scores.values() if ds.score >= 4]
    score = 0.0

    if low_dims:
        if result.improvements:
            score += 0.55
            joined = " ".join(result.improvements).lower()
            if any(re.search(pat, joined) for pat in _ACTIONABLE_VERBS):
                score += 0.20
        else:
            score += 0.10
    else:
        score += 0.65 if result.improvements else 0.50

    if high_dims:
        score += 0.25 if result.strengths else 0.05
    else:
        score += 0.25

    return round(min(1.0, score), 4)


def evaluate_reason(
    dialog: Dialog,
    result: ScoreResult,
    rubric: Mapping[DimensionName, RubricCriterion] = DEFAULT_RUBRIC,
) -> ReasonEvalResult:
    """Evaluate grounding, consistency, rubric coverage, specificity, and actionability."""
    quote_checks: List[QuoteCheckDetail] = []
    speaker_mismatches = 0
    grounded = 0

    for dim, ds in result.dimension_scores.items():
        for ev in ds.evidence:
            detail = check_evidence_quote(
                dialog=dialog,
                dimension=dim,
                turn_index=ev.turn_index,
                speaker=ev.speaker,
                quote=ev.quote,
            )
            quote_checks.append(detail)
            if not detail.speaker_matches:
                speaker_mismatches += 1
            if detail.turn_exists and detail.speaker_matches and detail.text_found:
                grounded += 1

    total_quotes = len(quote_checks)
    grounding_rate = (
        round(grounded / total_quotes, 4) if total_quotes > 0 else 0.0
    )

    consistency_score, violations = _check_score_reason_consistency(
        result.dimension_scores,
        result.overall_score_100,
        result.overall_reason,
    )
    coverage_rate, missing_dims = _check_rubric_coverage(result, rubric)
    specificity = _check_specificity(result, dialog)
    actionability = _check_actionability(result)

    overall_quality = round(
        0.30 * grounding_rate
        + 0.25 * consistency_score
        + 0.20 * coverage_rate
        + 0.15 * specificity
        + 0.10 * actionability,
        4,
    )

    notes: List[str] = []
    if total_quotes == 0:
        notes.append("No evidence quotes were provided.")
    elif grounded < total_quotes:
        notes.append(
            f"{total_quotes - grounded}/{total_quotes} evidence quotes failed verification."
        )
    if speaker_mismatches:
        notes.append(f"{speaker_mismatches} quote(s) had speaker role mismatches.")
    if violations:
        notes.append(f"{len(violations)} score-reason consistency violation(s) found.")
    if missing_dims:
        notes.append(
            "Dimensions under-covered in rationale: "
            + ", ".join(d.value for d in missing_dims)
        )

    return ReasonEvalResult(
        dialog_id=dialog.dialog_id,
        evidence_grounding_rate=grounding_rate,
        total_quotes=total_quotes,
        grounded_quotes=grounded,
        speaker_mismatch_count=speaker_mismatches,
        score_reason_consistency=consistency_score,
        rubric_coverage_rate=coverage_rate,
        specificity_score=specificity,
        actionability_score=actionability,
        overall_reason_quality=overall_quality,
        consistency_violations=violations,
        missing_rubric_dimensions=missing_dims,
        quote_checks=quote_checks,
        notes=notes,
    )


def evaluate_reasons_batch(
    dialogs: Sequence[Dialog],
    score_results: Mapping[str, ScoreResult],
    rubric: Mapping[DimensionName, RubricCriterion] = DEFAULT_RUBRIC,
) -> List[ReasonEvalResult]:
    """Run reason evaluation over a batch of dialogs."""
    return [
        evaluate_reason(dialog, score_results[dialog.dialog_id], rubric=rubric)
        for dialog in dialogs
    ]
