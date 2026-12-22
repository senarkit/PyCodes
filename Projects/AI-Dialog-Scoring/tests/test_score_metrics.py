"""Unit tests for pure-Python score evaluation metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dialog_scoring.evals.score_metrics import (  # noqa: E402
    bias,
    compute_flag_precision_recall,
    mae,
    pearson_r,
    quadratic_weighted_kappa,
    rmse,
    spearman_rho,
)


class TestScoreMetrics(unittest.TestCase):
    def test_basic_error_metrics(self) -> None:
        y_true = [10.0, 20.0, 30.0]
        y_pred = [12.0, 18.0, 36.0]
        self.assertAlmostEqual(mae(y_true, y_pred), 10.0 / 3.0, places=4)
        self.assertAlmostEqual(rmse(y_true, y_pred), ((4 + 4 + 36) / 3) ** 0.5, places=4)
        self.assertAlmostEqual(bias(y_true, y_pred), 6.0 / 3.0, places=4)

    def test_correlations(self) -> None:
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [2.0, 4.0, 6.0, 8.0, 10.0]
        self.assertAlmostEqual(pearson_r(x, y), 1.0, places=6)  # type: ignore[arg-type]
        self.assertAlmostEqual(spearman_rho(x, y), 1.0, places=6)  # type: ignore[arg-type]

        y_inv = [10.0, 8.0, 6.0, 4.0, 2.0]
        self.assertAlmostEqual(pearson_r(x, y_inv), -1.0, places=6)  # type: ignore[arg-type]
        self.assertAlmostEqual(spearman_rho(x, y_inv), -1.0, places=6)  # type: ignore[arg-type]

        # Constant vector yields None safely
        self.assertIsNone(pearson_r([3.0, 3.0, 3.0], [1.0, 2.0, 3.0]))

    def test_quadratic_weighted_kappa(self) -> None:
        self.assertAlmostEqual(
            quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]),  # type: ignore[arg-type]
            1.0,
            places=6,
        )
        # Reversed ordinal agreement is strongly negative
        qwk_bad = quadratic_weighted_kappa([1, 2, 4, 5], [5, 4, 2, 1])
        self.assertIsNotNone(qwk_bad)
        self.assertLess(qwk_bad, -0.5)  # type: ignore[arg-type]

    def test_flag_precision_recall(self) -> None:
        pairs = [
            (["requested_cvv", "requested_password"], ["requested_cvv"]),
            (["hostile_language"], ["hostile_language", "extra_flag"]),
        ]
        prec, rec = compute_flag_precision_recall(pairs)
        self.assertAlmostEqual(prec, 2 / 3, places=4)  # type: ignore[arg-type]
        self.assertAlmostEqual(rec, 2 / 3, places=4)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
