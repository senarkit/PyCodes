"""Unit tests for schemas and weighted rubric calculations."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pydantic import ValidationError  # noqa: E402

from dialog_scoring.rubric import (  # noqa: E402
    DEFAULT_RUBRIC,
    compute_weighted_overall,
    score_1_5_to_100,
    validate_rubric_weights,
)
from dialog_scoring.schemas import Dialog, DimensionName, Turn  # noqa: E402


class TestRubricAndSchemas(unittest.TestCase):
    def test_default_rubric_weights_sum_to_one(self) -> None:
        self.assertAlmostEqual(validate_rubric_weights(DEFAULT_RUBRIC), 1.0, places=6)

    def test_score_scaling(self) -> None:
        self.assertEqual(score_1_5_to_100(1.0), 0.0)
        self.assertEqual(score_1_5_to_100(3.0), 50.0)
        self.assertEqual(score_1_5_to_100(5.0), 100.0)
        self.assertEqual(score_1_5_to_100(6.0), 100.0)
        self.assertEqual(score_1_5_to_100(0.5), 0.0)

    def test_compute_weighted_overall(self) -> None:
        scores = {dim: 5 for dim in DEFAULT_RUBRIC}
        s15, s100 = compute_weighted_overall(scores, DEFAULT_RUBRIC)
        self.assertEqual(s15, 5.0)
        self.assertEqual(s100, 100.0)

        mixed = {
            DimensionName.ACCURACY: 4,    # 0.25 * 4 = 1.00
            DimensionName.RESOLUTION: 2,  # 0.25 * 2 = 0.50
            DimensionName.EMPATHY: 4,     # 0.20 * 4 = 0.80
            DimensionName.CLARITY: 3,     # 0.15 * 3 = 0.45
            DimensionName.COMPLIANCE: 5,  # 0.15 * 5 = 0.75 -> total 3.50
        }
        s15, s100 = compute_weighted_overall(mixed, DEFAULT_RUBRIC)
        self.assertEqual(s15, 3.5)
        self.assertEqual(s100, 62.5)

    def test_missing_dimension_raises(self) -> None:
        with self.assertRaises(ValueError):
            compute_weighted_overall({DimensionName.ACCURACY: 4}, DEFAULT_RUBRIC)

    def test_dialog_orders_turns_and_rejects_duplicates(self) -> None:
        dialog = Dialog(
            dialog_id="d1",
            turns=[
                Turn(turn_index=2, speaker="customer", text="Thanks"),
                Turn(turn_index=0, speaker="customer", text="Hi"),
                Turn(turn_index=1, speaker="agent", text="Hello!"),
            ],
        )
        self.assertEqual([t.turn_index for t in dialog.turns], [0, 1, 2])
        self.assertEqual(dialog.get_turn(1).speaker, "agent")  # type: ignore[union-attr]

        with self.assertRaises(ValidationError):
            Dialog(
                dialog_id="d_dup",
                turns=[
                    Turn(turn_index=0, speaker="customer", text="Hi"),
                    Turn(turn_index=0, speaker="agent", text="Hey"),
                ],
            )


if __name__ == "__main__":
    unittest.main()
