"""End-to-end tests for Judge, EvalRunner, golden dataset, and Markdown report."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dialog_scoring import (  # noqa: E402
    DialogScorer,
    EvalRunner,
    LLMReasonJudge,
    load_golden_jsonl,
    render_markdown_report,
)
from dialog_scoring.providers.base import ScoringProvider  # noqa: E402


class _FakeLLMJudgeProvider(ScoringProvider):
    name = "fake-llm"
    model = "fake-judge-1"

    def score_dialog(self, dialog, rubric=None):  # pragma: no cover - not called
        raise NotImplementedError

    def generate_json(self, system_prompt: str, user_prompt: str):
        return {
            "grounding": {"score": 5, "reason": "Quotes verified."},
            "score_alignment": {"score": 4, "reason": "Aligned well."},
            "completeness": {"score": 5, "reason": "Covers all dimensions."},
            "actionability": {"score": 4, "reason": "Clear suggestions."},
            "conciseness": {"score": 5, "reason": "Crisp writing."},
            "critique": "Solid scorecard overall.",
        }


class TestJudgeAndRunner(unittest.TestCase):
    def test_full_eval_on_golden_dataset(self) -> None:
        examples = load_golden_jsonl(ROOT / "data" / "golden_dialogs.jsonl")
        self.assertGreaterEqual(len(examples), 10)

        scorer = DialogScorer(provider_name="heuristic")
        runner = EvalRunner(scorer=scorer)
        report = runner.run(examples, repeatability_runs=3, repeatability_sample_size=3)

        self.assertEqual(report.score_metrics.num_examples, len(examples))
        self.assertEqual(report.repeatability_max_diff_100, 0.0)
        self.assertGreaterEqual(report.mean_evidence_grounding, 0.99)
        self.assertEqual(report.mean_score_reason_consistency, 1.0)
        self.assertGreater(report.score_metrics.overall_100.spearman_rho or 0.0, 0.8)
        self.assertEqual(len(report.worst_examples), 3)

        md = render_markdown_report(report)
        self.assertIn("# AI Dialog Scoring — Evaluation Report", md)
        self.assertIn("Score Accuracy vs Human Labels", md)
        self.assertIn("Reason Quality & Judge Evals", md)

    def test_llm_reason_judge_with_stub(self) -> None:
        examples = load_golden_jsonl(ROOT / "data" / "golden_dialogs.jsonl")
        scorer = DialogScorer(provider_name="heuristic")
        judge = LLMReasonJudge(_FakeLLMJudgeProvider())
        score_res = scorer.score(examples[0].dialog)
        jres = judge.judge(examples[0].dialog, score_res)

        self.assertEqual(jres.judge_provider, "fake-llm-judge")
        self.assertEqual(jres.verdict, "pass")
        self.assertAlmostEqual(jres.overall_judge_score, 4.6, places=2)


if __name__ == "__main__":
    unittest.main()
