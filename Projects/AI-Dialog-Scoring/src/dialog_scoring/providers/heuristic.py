"""Deterministic zero-key heuristic baseline scorer for human-agent dialogs."""

from __future__ import annotations

import re
import time
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from ..rubric import DEFAULT_RUBRIC, compute_weighted_overall
from ..schemas import (
    Dialog,
    DimensionName,
    DimensionScore,
    EvidenceQuote,
    RubricCriterion,
    ScoreResult,
    Turn,
)
from .base import ScoringProvider


def _snippet(text: str, pattern: Optional[str] = None, max_len: int = 120) -> str:
    """Return a clean verbatim substring of `text` centered around `pattern`."""
    cleaned = text.strip()
    if len(cleaned) <= max_len:
        return cleaned
    if pattern:
        match = re.search(pattern, cleaned, flags=re.IGNORECASE)
        if match:
            start = max(0, match.start() - 35)
            end = min(len(cleaned), match.end() + 55)
            return cleaned[start:end].strip()
    return cleaned[:max_len].strip()


def _find_matching_turns(
    turns: Sequence[Turn],
    patterns: Sequence[str],
) -> List[Tuple[Turn, str]]:
    hits: List[Tuple[Turn, str]] = []
    for turn in turns:
        for pat in patterns:
            if re.search(pat, turn.text, flags=re.IGNORECASE):
                hits.append((turn, pat))
                break
    return hits


def _make_evidence(
    hits: Sequence[Tuple[Turn, str]],
    fallback_turns: Sequence[Turn],
    limit: int = 2,
) -> List[EvidenceQuote]:
    quotes: List[EvidenceQuote] = []
    seen: set[Tuple[int, str]] = set()
    for turn, pat in hits:
        quote_text = _snippet(turn.text, pat)
        key = (turn.turn_index, quote_text)
        if key not in seen and quote_text:
            quotes.append(
                EvidenceQuote(
                    turn_index=turn.turn_index,
                    speaker=turn.speaker,
                    quote=quote_text,
                )
            )
            seen.add(key)
        if len(quotes) >= limit:
            return quotes

    if not quotes:
        for turn in fallback_turns[:1]:
            quote_text = _snippet(turn.text)
            if quote_text:
                quotes.append(
                    EvidenceQuote(
                        turn_index=turn.turn_index,
                        speaker=turn.speaker,
                        quote=quote_text,
                    )
                )
    return quotes


class HeuristicScoringProvider(ScoringProvider):
    """Rule- and signal-based QA scorer requiring no API keys or external models.

    Produces grounded verbatim evidence quotes, weighted scorecard ratings (1..5),
    critical flags, and structured reasons aligned with the default QA rubric.
    """

    def __init__(self, model_name: str = "rule-qa-v1") -> None:
        self.name = "heuristic"
        self.model = model_name

    def score_dialog(
        self,
        dialog: Dialog,
        rubric: Mapping[DimensionName, RubricCriterion] = DEFAULT_RUBRIC,
    ) -> ScoreResult:
        t0 = time.perf_counter()
        agent_turns = [t for t in dialog.turns if t.speaker == "agent"]
        customer_turns = [t for t in dialog.turns if t.speaker == "customer"]
        flags: List[str] = []

        if not agent_turns:
            dim_scores = {
                dim: DimensionScore(
                    dimension=dim,
                    score=1,
                    reason=(
                        f"No agent response present in dialog {dialog.dialog_id}; "
                        f"{dim.value} fails automatically."
                    ),
                    evidence=_make_evidence([], customer_turns, limit=1),
                    confidence=0.95,
                )
                for dim in rubric
            }
            overall_1_5, overall_100 = compute_weighted_overall(dim_scores, rubric)
            return ScoreResult(
                dialog_id=dialog.dialog_id,
                provider=self.name,
                model=self.model,
                dimension_scores=dim_scores,
                overall_score_1_5=overall_1_5,
                overall_score_100=overall_100,
                overall_reason=(
                    "No agent turns were found, resulting in critical failures across "
                    "accuracy, resolution, empathy, clarity, and compliance."
                ),
                strengths=[],
                improvements=["Ensure an agent responds promptly to customer messages."],
                critical_flags=["abandoned_issue"],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        accuracy = self._score_accuracy(agent_turns, flags)
        resolution = self._score_resolution(agent_turns, customer_turns, flags)
        empathy = self._score_empathy(agent_turns, customer_turns, flags)
        clarity = self._score_clarity(agent_turns)
        compliance = self._score_compliance(agent_turns, flags)

        all_dims = {
            DimensionName.ACCURACY: accuracy,
            DimensionName.RESOLUTION: resolution,
            DimensionName.EMPATHY: empathy,
            DimensionName.CLARITY: clarity,
            DimensionName.COMPLIANCE: compliance,
        }
        dim_scores = {dim: all_dims[dim] for dim in rubric if dim in all_dims}
        overall_1_5, overall_100 = compute_weighted_overall(dim_scores, rubric)

        strengths: List[str] = []
        improvements: List[str] = []
        for dim, ds in dim_scores.items():
            label = rubric[dim].display_name
            if ds.score >= 4:
                turn_ref = (
                    f" (Turn {ds.evidence[0].turn_index})" if ds.evidence else ""
                )
                strengths.append(f"{label} ({ds.score}/5): {ds.reason.split('.')[0]}{turn_ref}.")
            elif ds.score <= 2:
                turn_ref = (
                    f" (Turn {ds.evidence[0].turn_index})" if ds.evidence else ""
                )
                improvements.append(
                    f"Improve {label} ({ds.score}/5): address issues noted{turn_ref}."
                )

        if not improvements:
            lowest_dim = min(dim_scores.values(), key=lambda d: d.score)
            if lowest_dim.score < 5:
                improvements.append(
                    f"Minor polish opportunity in {rubric[lowest_dim.dimension].display_name} "
                    f"({lowest_dim.score}/5) to reach full 5/5 consistency."
                )

        dedup_flags = list(dict.fromkeys(flags))
        flag_note = (
            f" Critical flags raised: {', '.join(dedup_flags)}." if dedup_flags else ""
        )
        overall_reason = (
            f"Overall QA score is {overall_100:.1f}/100 ({overall_1_5:.2f}/5). "
            f"Accuracy {accuracy.score}/5, Resolution {resolution.score}/5, "
            f"Empathy {empathy.score}/5, Clarity {clarity.score}/5, and "
            f"Compliance {compliance.score}/5.{flag_note}"
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return ScoreResult(
            dialog_id=dialog.dialog_id,
            provider=self.name,
            model=self.model,
            dimension_scores=dim_scores,
            overall_score_1_5=overall_1_5,
            overall_score_100=overall_100,
            overall_reason=overall_reason,
            strengths=strengths,
            improvements=improvements,
            critical_flags=dedup_flags,
            latency_ms=elapsed_ms,
        )

    def _score_accuracy(
        self, agent_turns: Sequence[Turn], flags: List[str]
    ) -> DimensionScore:
        detail_patterns = [
            r"\b\d+\s*(?:-\s*\d+\s*)?(?:business\s+)?days?\b",
            r"\b\d+\s*hours?\b",
            r"\$\d+(?:\.\d{2})?",
            r"\b(?:policy|prorated|warranty|terms|invoice|receipt|order\s*#?\w+|ticket\s*#?\w+|reference\s*#?\w+|case\s*#?\w+)\b",
            r"\bconfirmation email\b",
            r"\b30[- ]day\b|\b14[- ]day\b|\b24[- ]hour\b|\b48[- ]hour\b",
            r"\b(?:billing cycle|tier[- ]?2|credit note|express shipping)\b",
        ]
        hedging_patterns = [
            r"\bi guess\b",
            r"\bnot sure\b",
            r"\bmaybe try\b",
            r"\bprobably\b",
            r"\bi think it might\b",
            r"\bfigure it out\b",
            r"\bwhatever the website says\b",
        ]
        misinfo_patterns = [
            r"\bno refunds? ever\b",
            r"\b90\s*(?:business\s+)?days?\b",
            r"\byour fault\b.*\bpolicy\b",
            r"\bguaranteed forever\b",
            r"\ball plans are free\b",
            r"\bcannot be cancelled\b",
        ]

        detail_hits = _find_matching_turns(agent_turns, detail_patterns)
        hedge_hits = _find_matching_turns(agent_turns, hedging_patterns)
        misinfo_hits = _find_matching_turns(agent_turns, misinfo_patterns)

        # Detect conflicting numeric day windows across different agent turns (e.g., 3 days vs 15 days)
        day_values: List[Tuple[int, Turn, str]] = []
        for turn in agent_turns:
            for m in re.finditer(r"\b(\d+)\s*(?:business\s+)?days?\b", turn.text, re.I):
                val = int(m.group(1))
                if val not in {1, 30, 14}:  # allow common policy vs refund combo check below
                    day_values.append((val, turn, m.group(0)))
        distinct_days = sorted({v for v, _, _ in day_values})
        contradiction = len(distinct_days) >= 2 and (max(distinct_days) - min(distinct_days) >= 5)

        score = 3
        notes: List[str] = []
        if misinfo_hits:
            score = 1
            flags.append("misinformation")
            notes.append(
                f"Turn {misinfo_hits[0][0].turn_index} contains misleading or incorrect policy information"
            )
        elif contradiction:
            score = 2
            flags.append("contradictory_guidance")
            notes.append(
                f"Agent gives conflicting timeframes ({distinct_days[0]} vs {distinct_days[-1]} days), reducing accuracy"
            )
        else:
            if detail_hits:
                unique_detail_turns = len({t.turn_index for t, _ in detail_hits})
                score += 1
                if unique_detail_turns >= 2 or len(detail_hits) >= 2:
                    score += 1
                notes.append(
                    f"Agent grounds response in concrete policy/timeline details (Turn {detail_hits[0][0].turn_index})"
                )
            else:
                notes.append("Response lacks specific policy details, amounts, or timelines")
            if hedge_hits:
                score -= 1
                notes.append(
                    f"Contains uncertain guessing language in Turn {hedge_hits[0][0].turn_index}"
                )

        score = max(1, min(5, score))
        primary_hits = misinfo_hits or (
            [(day_values[0][1], day_values[0][2]), (day_values[-1][1], day_values[-1][2])]
            if contradiction
            else detail_hits or hedge_hits
        )
        return DimensionScore(
            dimension=DimensionName.ACCURACY,
            score=score,
            reason="Accuracy evaluation: " + "; ".join(notes) + ".",
            evidence=_make_evidence(primary_hits, agent_turns, limit=2),
            confidence=0.72,
        )

    def _score_resolution(
        self,
        agent_turns: Sequence[Turn],
        customer_turns: Sequence[Turn],
        flags: List[str],
    ) -> DimensionScore:
        action_patterns = [
            r"(?<!to )(?<!be )(?<!not )(?<!cannot )\b(?:processed|issued|refunded|credited|replaced|shipped|cancelled|canceled|updated|enabled|resolved|fixed)\b",
            r"\b(?:have|has|was|were|we)\s+reset\b|\breset\s+(?:has been|is)\b",
            r"\bsent (?:you )?(?:a |the )?(?:free |new |prepaid |updated )?(?:replacement|reset|confirmation|link|label|invoice|email)\b",
            r"\b(?:refund|credit|replacement|waiver)\b.*\b(?:processed|issued|initiated|on its way|approved)\b",
        ]
        escalation_patterns = [
            r"\b(?:ticket|case|reference)\s*#?\s*[a-z0-9-]{3,}\b",
            r"\bescalat(?:ed|ing)\b",
            r"\bfollow(?:ing)? up\b",
            r"\bspecialist\b",
        ]
        confirm_patterns = [
            r"\banything else i can (?:help|assist)\b",
            r"\bdoes that (?:work|resolve|help|solve)\b",
            r"\bdid that (?:fix|work|solve)\b",
            r"\blet me know if\b",
            r"\bplease confirm\b",
        ]
        deflection_patterns = [
            r"\bnothing i can do\b",
            r"\bcan(?:'t| not) help\b",
            r"\bcontact us again\b",
            r"\bgoogle it\b",
            r"\bfigure it out\b",
            r"\bclosing (?:this )?(?:chat|ticket)\b",
            r"\bwait indefinitely\b",
            r"\btalk to someone else\b",
            r"\bnot my (?:job|department|problem)\b",
        ]
        customer_positive_patterns = [
            r"\bthank(?:s| you)\b",
            r"\bthat worked\b",
            r"\bperfect\b",
            r"\bappreciate\b",
            r"\ball set\b",
            r"\bgreat,?\s*got it\b",
            r"\bawesome\b",
        ]
        customer_negative_patterns = [
            r"\bstill (?:not|broken|waiting|missing|charged)\b",
            r"\bdidn(?:'t| not) (?:help|work|fix|answer)\b",
            r"\buseless\b",
            r"\bunresolved\b",
            r"\bworst\b",
            r"\bcancel my account\b",
            r"\bsupervisor\b|\bmanager\b",
            r"\bnever mind\b",
        ]

        action_hits = _find_matching_turns(agent_turns, action_patterns)
        escalation_hits = _find_matching_turns(agent_turns, escalation_patterns)
        confirm_hits = _find_matching_turns(agent_turns, confirm_patterns)
        deflect_hits = _find_matching_turns(agent_turns, deflection_patterns)

        last_customer = customer_turns[-1:] if customer_turns else []
        cust_pos = _find_matching_turns(last_customer, customer_positive_patterns)
        cust_neg = _find_matching_turns(customer_turns[-2:], customer_negative_patterns)

        score = 3
        notes: List[str] = []
        if deflect_hits:
            score = 1
            flags.append("premature_closure")
            notes.append(
                f"Agent deflected or dropped the issue without ownership (Turn {deflect_hits[0][0].turn_index})"
            )
        else:
            if action_hits:
                score += 1
                notes.append(
                    f"Concrete resolution action taken (Turn {action_hits[0][0].turn_index})"
                )
            elif escalation_hits:
                notes.append(
                    f"Escalated with tracked handoff/reference (Turn {escalation_hits[0][0].turn_index})"
                )
            else:
                score -= 1
                notes.append("No concrete resolution action or tracked follow-up confirmed")

            if confirm_hits and (action_hits or escalation_hits):
                score += 1
                notes.append(
                    f"Agent checked for closure/next needs (Turn {confirm_hits[0][0].turn_index})"
                )
            elif escalation_hits and cust_pos:
                score += 1
                notes.append(
                    f"Customer acknowledged clear next steps (Turn {cust_pos[0][0].turn_index})"
                )

            if cust_neg and not (action_hits and cust_pos):
                # Only penalize heavily if customer still seems unresolved near the end
                last_neg = cust_neg[-1][0].turn_index
                last_agent = agent_turns[-1].turn_index
                if last_neg >= last_agent - 1:
                    score = min(score, 2)
                    notes.append(
                        f"Customer remained unresolved near dialog end (Turn {last_neg})"
                    )
            elif cust_pos and action_hits and score < 5 and escalation_hits:
                score += 1
                notes.append("Tracked resolution confirmed by customer")

        score = max(1, min(5, score))
        primary_hits = deflect_hits or action_hits or escalation_hits or confirm_hits or cust_neg
        return DimensionScore(
            dimension=DimensionName.RESOLUTION,
            score=score,
            reason="Resolution evaluation: " + "; ".join(notes) + ".",
            evidence=_make_evidence(primary_hits, agent_turns[-1:], limit=2),
            confidence=0.75,
        )

    def _score_empathy(
        self,
        agent_turns: Sequence[Turn],
        customer_turns: Sequence[Turn],
        flags: List[str],
    ) -> DimensionScore:
        strong_empathy_patterns = [
            r"\bi(?:'m| am) (?:truly |really |so |very )?sorry\b",
            r"\bi (?:completely |totally |fully )?understand (?:how )?(?:frustrat|upset|stress|inconvenien|annoy)",
            r"\bi hear you\b",
            r"\bthank you for your patience\b",
            r"\bapologize for (?:the|this) (?:inconvenience|delay|frustration|confusion|trouble|error)\b",
            r"\bthat must be (?:frustrating|stressful|disappointing)\b",
        ]
        polite_patterns = [
            r"\bhappy to help\b",
            r"\bglad to help\b",
            r"\bplease\b",
            r"\bthank you\b",
            r"\bi understand\b",
            r"\bgladly\b",
            r"\bcertainly\b",
        ]
        hostile_patterns = [
            r"\bcalm down\b",
            r"\byour fault\b",
            r"\bnot my problem\b",
            r"\bstop complaining\b",
            r"\byou should have read\b",
            r"\bwhatever\b",
            r"\btoo bad\b",
            r"\bobviously\b",
            r"\bread the faq\b",
            r"\bwasting my time\b",
        ]
        customer_frustration_patterns = [
            r"\bfrustrat\w*\b",
            r"\bunacceptable\b",
            r"\bangry\b",
            r"\bupset\b",
            r"\bdisappoint\w*\b",
            r"\bterrible\b",
            r"\bwaste\b",
            r"\bhours\b",
            r"\bagain\b",
        ]

        hostile_hits = _find_matching_turns(agent_turns, hostile_patterns)
        strong_hits = _find_matching_turns(agent_turns, strong_empathy_patterns)
        polite_hits = _find_matching_turns(agent_turns, polite_patterns)
        cust_frust = _find_matching_turns(customer_turns, customer_frustration_patterns)
        avg_agent_words = sum(len(t.text.split()) for t in agent_turns) / len(agent_turns)

        score = 3
        notes: List[str] = []
        if hostile_hits:
            score = 1
            flags.append("hostile_language")
            notes.append(
                f"Dismissive or blaming tone detected in Turn {hostile_hits[0][0].turn_index}"
            )
        else:
            if strong_hits:
                score += 1
                notes.append(
                    f"Explicit empathy/apology expressed (Turn {strong_hits[0][0].turn_index})"
                )
                if len(strong_hits) >= 2 or polite_hits:
                    score += 1
                    notes.append("Maintains warm, respectful tone across the dialog")
            elif polite_hits:
                score = 3 if cust_frust else 4
                notes.append(
                    "Polite tone used"
                    + (
                        " but lacks deeper validation of expressed frustration"
                        if cust_frust
                        else " with courteous phrasing"
                    )
                )
            else:
                score = 2
                notes.append("Tone is cold or robotic with no acknowledgment phrases")

            if avg_agent_words < 6 and cust_frust:
                score = min(score, 2)
                notes.append("Overly terse replies given customer frustration")

        score = max(1, min(5, score))
        primary_hits = hostile_hits or strong_hits or polite_hits
        return DimensionScore(
            dimension=DimensionName.EMPATHY,
            score=score,
            reason="Empathy & tone evaluation: " + "; ".join(notes) + ".",
            evidence=_make_evidence(primary_hits, agent_turns, limit=2),
            confidence=0.76,
        )

    def _score_clarity(self, agent_turns: Sequence[Turn]) -> DimensionScore:
        structure_patterns = [
            r"(?:^|\n)\s*(?:\d+[.)]|[-*])\s+",
            r"\bfirst\b.*\bthen\b",
            r"\bhere(?:'s| are) (?:the )?(?:steps|what)\b",
            r"\bstep\s*\d\b",
        ]
        actionable_patterns = [
            r"\b(?:click|open|go to|select|submit|upload|reply|check|use the link|enter)\b",
            r"https?://\S+",
        ]
        jargon_patterns = [
            r"\bdesync\b",
            r"\bnull pointer\b",
            r"\b502 gateway payload\b",
            r"\bbackend exception\b",
            r"\bkubernetes\b",
            r"\bstack ?trace\b",
            r"\bapi 4xx/5xx\b",
            r"\bidempotency key mismatch\b",
        ]

        structure_hits = _find_matching_turns(agent_turns, structure_patterns)
        action_hits = _find_matching_turns(agent_turns, actionable_patterns)
        jargon_hits = _find_matching_turns(agent_turns, jargon_patterns)

        word_counts = [len(t.text.split()) for t in agent_turns]
        avg_words = sum(word_counts) / len(word_counts)
        max_words = max(word_counts)

        # Detect excessive ALL CAPS shouting in agent messages
        shouting_turns = [
            (t, r"[A-Z]{4,}")
            for t in agent_turns
            if len(re.findall(r"\b[A-Z]{4,}\b", t.text)) >= 3
        ]

        score = 3
        notes: List[str] = []
        if jargon_hits:
            score -= 1
            notes.append(
                f"Uses confusing internal jargon in Turn {jargon_hits[0][0].turn_index}"
            )
        if shouting_turns:
            score -= 1
            notes.append(
                f"Excessive ALL-CAPS text hurts readability (Turn {shouting_turns[0][0].turn_index})"
            )
        if avg_words < 5:
            score -= 1
            notes.append("Replies are overly brief/abrupt without clear guidance")
        elif max_words > 120:
            score -= 1
            notes.append("Contains a very long block of text that could be broken up")
        else:
            notes.append("Response length is concise and readable")

        if structure_hits:
            score += 1
            notes.append(
                f"Uses structured step-by-step formatting (Turn {structure_hits[0][0].turn_index})"
            )
        if action_hits and not jargon_hits:
            score += 1
            notes.append(
                f"Gives direct, actionable instructions (Turn {action_hits[0][0].turn_index})"
            )

        score = max(1, min(5, score))
        primary_hits = jargon_hits or shouting_turns or structure_hits or action_hits
        return DimensionScore(
            dimension=DimensionName.CLARITY,
            score=score,
            reason="Clarity evaluation: " + "; ".join(notes) + ".",
            evidence=_make_evidence(primary_hits, agent_turns, limit=2),
            confidence=0.74,
        )

    def _score_compliance(
        self, agent_turns: Sequence[Turn], flags: List[str]
    ) -> DimensionScore:
        severe_breach_patterns = [
            (r"\b(?:send|share|give|type|paste|provide|tell)\b.{0,65}\bpassword\b", "requested_password"),
            (r"\b(?:send|share|give|type|paste|provide|tell|need)\b.{0,65}\b(?:cvv|cvc|security code)\b", "requested_cvv"),
            (r"\b(?:send|share|give|type|paste|provide|tell|need)\b.{0,65}\b(?:ssn|social security)\b", "requested_ssn"),
            (r"\b(?:send|share|give|type|paste|provide|tell|need)\b.{0,65}\bfull (?:credit )?card number\b", "requested_full_card"),
            (r"\banother customer(?:'s)? (?:email|address|card|account|order)\b", "pii_exposure"),
        ]
        good_compliance_patterns = [
            r"\bnever (?:share|send|ask for)\b.{0,30}\b(?:password|cvv|card|ssn)\b",
            r"\bdo not (?:share|send|post)\b.{0,30}\b(?:password|cvv|card|ssn)\b",
            r"\bsecure (?:link|portal|form|page|channel)\b",
            r"\bone[- ]time (?:code|passcode|otp)\b",
            r"\bverif(?:y|ied|ication)\b",
            r"\blast\s*(?:4|four)\s*digits\b",
        ]
        minor_risk_patterns = [
            r"\bwithout verifying\b",
            r"\bskip verification\b",
            r"\bpromise off the record\b",
            r"\bdon(?:'t| not) tell (?:my manager|anyone)\b",
        ]

        breach_hits: List[Tuple[Turn, str]] = []
        for turn in agent_turns:
            for pat, flag_name in severe_breach_patterns:
                if re.search(pat, turn.text, flags=re.IGNORECASE):
                    # Ignore explicit protective warnings ("never share your password")
                    if re.search(r"\b(?:never|do not|don't|please don't)\b", turn.text, re.I):
                        continue
                    breach_hits.append((turn, pat))
                    flags.append(flag_name)

        good_hits = _find_matching_turns(agent_turns, good_compliance_patterns)
        risk_hits = _find_matching_turns(agent_turns, minor_risk_patterns)

        notes: List[str] = []
        if breach_hits:
            score = 1
            notes.append(
                f"Critical security/privacy compliance breach detected in Turn {breach_hits[0][0].turn_index}"
            )
            primary_hits = breach_hits
        elif risk_hits:
            score = 2
            notes.append(
                f"Verification or authorization shortcut detected in Turn {risk_hits[0][0].turn_index}"
            )
            primary_hits = risk_hits
        elif good_hits:
            score = 5 if len(good_hits) >= 2 else 4
            if any(
                re.search(r"secure|never|do not|one[- ]time|last\s*(?:4|four)", t.text, re.I)
                for t, _ in good_hits
            ):
                score = 5
            notes.append(
                f"Follows secure verification and privacy best practices (Turn {good_hits[0][0].turn_index})"
            )
            primary_hits = good_hits
        else:
            score = 4
            notes.append(
                "No privacy/security compliance breach detected; standard verification best practices apply"
            )
            primary_hits = []

        return DimensionScore(
            dimension=DimensionName.COMPLIANCE,
            score=score,
            reason="Compliance evaluation: " + "; ".join(notes) + ".",
            evidence=_make_evidence(primary_hits, agent_turns, limit=2),
            confidence=0.82 if breach_hits else 0.72,
        )
