"""Unit tests for reason grounding and consistency evaluators."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dialog_scoring.evals.reason_evals import check_evidence_quote, evaluate_reason  # noqa: E402
from dialog_scoring.schemas import (  # noqa: E402
    Dialog,
    DimensionName,
    DimensionScore,
    EvidenceQuote,
    ScoreResult,
    Turn,
)


def _sample_dialog() -> Dialog:
    return Dialog(
        dialog_id="ev_1",
        turns=[
            Turn(turn_index=0, speaker="customer", text="I want a refund for order #123."),
            Turn(
                turn_index=1,
                speaker="agent",
                text="I'm sorry for the delay. I issued your refund, arriving in 5 business days.",
            ),
        ],
    )


class TestReasonEvals(unittest.TestCase):
    def test_quote_check_variants(self) -> None:
        dialog = _sample_dialog()

        exact = check_evidence_quote(
            dialog, DimensionName.RESOLUTION, 1, "agent", "I issued your refund"
        )
        self.assertEqual(exact.match_type, "exact")
        self.assertTrue(exact.speaker_matches)

        norm = check_evidence_quote(
            dialog, DimensionName.RESOLUTION, 1, "agent", "i issued your refund!"
        )
        self.assertEqual(norm.match_type, "normalized")

        mismatch = check_evidence_quote(
            dialog, DimensionName.RESOLUTION, 1, "customer", "I issued your refund"
        )
        self.assertFalse(mismatch.speaker_matches)

        missing = check_evidence_quote(
            dialog, DimensionName.RESOLUTION, 1, "agent", "completely fabricated sentence xyz"
        )
        self.assertEqual(missing.match_type, "missing")
        self.assertFalse(missing.text_found)

    def test_detects_score_reason_contradiction(self) -> None:
        dialog = _sample_dialog()
        bad_result = ScoreResult(
            dialog_id="ev_1",
            provider="mock",
            model="m1",
            overall_score_1_5=4.6,
            overall_score_100=90.0,
            overall_reason=(
                "Accuracy, resolution, empathy, clarity, and compliance look great overall."
            ),
            dimension_scores={
                DimensionName.ACCURACY: DimensionScore(
                    dimension=DimensionName.ACCURACY,
                    score=5,
                    reason="Accuracy failed: contains misleading incorrect policy in Turn 1.",
                    evidence=[
                        EvidenceQuote(
                            turn_index=1,
                            speaker="agent",
                            quote="arriving in 5 business days",
                        )
                    ],
                ),
                DimensionName.RESOLUTION: DimensionScore(
                    dimension=DimensionName.RESOLUTION,
                    score=4,
                    reason="Resolution completed with refund in Turn 1.",
                    evidence=[
                        EvidenceQuote(
                            turn_index=1,
                            speaker="agent",
                            quote="I issued your refund",
                        )
                    ],
                ),
                DimensionName.EMPATHY: DimensionScore(
                    dimension=DimensionName.EMPATHY,
                    score=5,
                    reason="Empathy apology present in Turn 1.",
                    evidence=[
                        EvidenceQuote(turn_index=1, speaker="agent", quote="I'm sorry")
                    ],
                ),
                DimensionName.CLARITY: DimensionScore(
                    dimension=DimensionName.CLARITY,
                    score=4,
                    reason="Clarity is concise and direct in Turn 1.",
                    evidence=[
                        EvidenceQuote(turn_index=1, speaker="agent", quote="5 business days")
                    ],
                ),
                DimensionName.COMPLIANCE: DimensionScore(
                    dimension=DimensionName.COMPLIANCE,
                    score=5,
                    reason="No privacy/security compliance breach detected in Turn 1.",
                    evidence=[
                        EvidenceQuote(
                            turn_index=1, speaker="agent", quote="fabricated quote nope"
                        )
                    ],
                ),
            },
        )

        ev = evaluate_reason(dialog, bad_result)
        self.assertEqual(ev.total_quotes, 5)
        self.assertEqual(ev.grounded_quotes, 4)
        self.assertAlmostEqual(ev.evidence_grounding_rate, 0.8, places=4)
        # Only accuracy has a contradiction; negated compliance phrase must NOT trigger
        self.assertEqual(len(ev.consistency_violations), 1)
        self.assertIn("accuracy", ev.consistency_violations[0])


if __name__ == "__main__":
    unittest.main()
