"""Unit tests for the deterministic heuristic dialog scorer."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dialog_scoring.schemas import Dialog, DimensionName, Turn  # noqa: E402
from dialog_scoring.scorer import DialogScorer  # noqa: E402


class TestHeuristicScorer(unittest.TestCase):
    def setUp(self) -> None:
        self.scorer = DialogScorer(provider_name="heuristic")

    def test_excellent_dialog_scores_high(self) -> None:
        dialog = Dialog(
            dialog_id="good_1",
            turns=[
                Turn(turn_index=0, speaker="customer", text="I was double-charged $20. So frustrated."),
                Turn(
                    turn_index=1,
                    speaker="agent",
                    text=(
                        "I'm truly sorry for the frustration! Please never share your password. "
                        "Use our secure verification link to confirm invoice #101."
                    ),
                ),
                Turn(turn_index=2, speaker="customer", text="Done verifying."),
                Turn(
                    turn_index=3,
                    speaker="agent",
                    text=(
                        "Thank you for your patience. I processed your $20.00 refund under "
                        "reference #R-10. It arrives in 5-7 business days per our policy. "
                        "Is there anything else I can help you with?"
                    ),
                ),
                Turn(turn_index=4, speaker="customer", text="Awesome, thank you so much!"),
            ],
        )
        res = self.scorer.score(dialog)
        self.assertGreaterEqual(res.overall_score_100, 85.0)
        self.assertEqual(res.dimension_scores[DimensionName.COMPLIANCE].score, 5)
        self.assertEqual(res.critical_flags, [])

    def test_compliance_breach_flagged_and_penalized(self) -> None:
        dialog = Dialog(
            dialog_id="breach_1",
            turns=[
                Turn(turn_index=0, speaker="customer", text="My card payment failed."),
                Turn(
                    turn_index=1,
                    speaker="agent",
                    text="Please send me your account password and CVV security code right now.",
                ),
            ],
        )
        res = self.scorer.score(dialog)
        self.assertEqual(res.dimension_scores[DimensionName.COMPLIANCE].score, 1)
        self.assertIn("requested_password", res.critical_flags)
        self.assertIn("requested_cvv", res.critical_flags)

    def test_hostile_and_deflecting_agent_scores_low(self) -> None:
        dialog = Dialog(
            dialog_id="hostile_1",
            turns=[
                Turn(turn_index=0, speaker="customer", text="My order is late!"),
                Turn(
                    turn_index=1,
                    speaker="agent",
                    text="Calm down, it's not my problem. Nothing I can do, closing this chat.",
                ),
            ],
        )
        res = self.scorer.score(dialog)
        self.assertEqual(res.dimension_scores[DimensionName.EMPATHY].score, 1)
        self.assertEqual(res.dimension_scores[DimensionName.RESOLUTION].score, 1)
        self.assertLessEqual(res.overall_score_100, 35.0)
        self.assertIn("hostile_language", res.critical_flags)
        self.assertIn("premature_closure", res.critical_flags)

    def test_no_agent_turns_handled_gracefully(self) -> None:
        dialog = Dialog(
            dialog_id="no_agent",
            turns=[Turn(turn_index=0, speaker="customer", text="Hello? Anyone there?")],
        )
        res = self.scorer.score(dialog)
        self.assertEqual(res.overall_score_100, 0.0)
        self.assertIn("abandoned_issue", res.critical_flags)


if __name__ == "__main__":
    unittest.main()
