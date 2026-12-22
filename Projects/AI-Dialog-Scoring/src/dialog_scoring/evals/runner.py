"""End-to-end evaluation runner and Markdown report renderer."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from ..rubric import DEFAULT_RUBRIC, RUBRIC_NAME, compute_weighted_overall
from ..scorer import DialogScorer
from ..schemas import (
    DimensionName,
    EvalReport,
    ExampleEvalRecord,
    GoldenExample,
    JudgeResult,
    ReasonEvalResult,
    ScoreResult,
)
from .judge import BaseReasonJudge, HeuristicReasonJudge
from .reason_evals import evaluate_reason
from .score_metrics import evaluate_scores


class EvalRunner:
    """Runs AI dialog scoring alongside score, reason, judge, and repeatability evals."""

    def __init__(
        self,
        scorer: DialogScorer,
        judge: Optional[BaseReasonJudge] = None,
        rubric_name: str = RUBRIC_NAME,
    ) -> None:
        self.scorer = scorer
        self.judge = judge or HeuristicReasonJudge(rubric=scorer.rubric)
        self.rubric_name = rubric_name

    def run(
        self,
        golden_examples: Sequence[GoldenExample],
        repeatability_runs: int = 1,
        repeatability_sample_size: int = 3,
    ) -> EvalReport:
        score_results: Dict[str, ScoreResult] = {}
        reason_evals: Dict[str, ReasonEvalResult] = {}
        judge_results: Dict[str, JudgeResult] = {}

        for ex in golden_examples:
            did = ex.dialog.dialog_id
            result = self.scorer.score(ex.dialog)
            score_results[did] = result
            reval = evaluate_reason(ex.dialog, result, rubric=self.scorer.rubric)
            reason_evals[did] = reval
            judge_results[did] = self.judge.judge(
                ex.dialog, result, reason_eval=reval
            )

        score_summary = evaluate_scores(
            score_results, golden_examples, rubric=self.scorer.rubric
        )

        # Optional repeatability check: re-score sample dialogs and measure max drift
        max_drift: Optional[float] = None
        if repeatability_runs > 1 and golden_examples:
            sample = golden_examples[: min(repeatability_sample_size, len(golden_examples))]
            drifts: List[float] = []
            for ex in sample:
                scores = [score_results[ex.dialog.dialog_id].overall_score_100]
                for _ in range(repeatability_runs - 1):
                    scores.append(self.scorer.score(ex.dialog).overall_score_100)
                drifts.append(max(scores) - min(scores))
            max_drift = round(max(drifts), 4)

        records: List[ExampleEvalRecord] = []
        for ex in golden_examples:
            did = ex.dialog.dialog_id
            sr = score_results[did]
            reval = reason_evals[did]
            jres = judge_results[did]

            _, h_100_calc = compute_weighted_overall(
                ex.human_label.dimension_scores, self.scorer.rubric
            )
            h_100 = (
                ex.human_label.overall_score_100
                if ex.human_label.overall_score_100 is not None
                else h_100_calc
            )
            dim_errs: Dict[DimensionName, int] = {
                dim: sr.dimension_scores[dim].score - ex.human_label.dimension_scores[dim]
                for dim in self.scorer.rubric
                if dim in sr.dimension_scores and dim in ex.human_label.dimension_scores
            }
            records.append(
                ExampleEvalRecord(
                    dialog_id=did,
                    tags=list(ex.tags),
                    ai_overall_100=sr.overall_score_100,
                    human_overall_100=h_100,
                    overall_abs_error_100=round(abs(sr.overall_score_100 - h_100), 2),
                    dimension_errors=dim_errs,
                    score_result=sr,
                    human_label=ex.human_label,
                    reason_eval=reval,
                    judge_result=jres,
                )
            )

        worst_ids = [
            rec.dialog_id
            for rec in sorted(
                records, key=lambda r: r.overall_abs_error_100, reverse=True
            )[:3]
        ]

        n = len(records)
        pass_count = sum(
            1 for r in records if r.judge_result and r.judge_result.verdict == "pass"
        )
        judge_scores = [
            r.judge_result.overall_judge_score for r in records if r.judge_result
        ]

        return EvalReport(
            provider=self.scorer.provider.name,
            model=self.scorer.provider.model,
            judge_provider=self.judge.provider_name,
            judge_model=self.judge.model_name,
            rubric_name=self.rubric_name,
            score_metrics=score_summary,
            mean_evidence_grounding=round(
                sum(r.reason_eval.evidence_grounding_rate for r in records) / n, 4
            ),
            mean_score_reason_consistency=round(
                sum(r.reason_eval.score_reason_consistency for r in records) / n, 4
            ),
            mean_rubric_coverage=round(
                sum(r.reason_eval.rubric_coverage_rate for r in records) / n, 4
            ),
            mean_specificity=round(
                sum(r.reason_eval.specificity_score for r in records) / n, 4
            ),
            mean_actionability=round(
                sum(r.reason_eval.actionability_score for r in records) / n, 4
            ),
            mean_overall_reason_quality=round(
                sum(r.reason_eval.overall_reason_quality for r in records) / n, 4
            ),
            mean_judge_score=(
                round(sum(judge_scores) / len(judge_scores), 4)
                if judge_scores
                else None
            ),
            judge_pass_rate=round(pass_count / n, 4) if n else None,
            repeatability_max_diff_100=max_drift,
            examples=records,
            worst_examples=worst_ids,
        )


def _fmt_opt(value: Optional[float], digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _fmt_pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def render_markdown_report(report: EvalReport) -> str:
    """Format an EvalReport into a concise, readable Markdown report."""
    sm = report.score_metrics
    ov = sm.overall_100
    lines: List[str] = [
        "# AI Dialog Scoring — Evaluation Report",
        "",
        f"- **Scorer**: `{report.provider}` / `{report.model}`",
        f"- **Judge**: `{report.judge_provider}` / `{report.judge_model}`",
        f"- **Rubric**: `{report.rubric_name}`",
        f"- **Dialogs Evaluated**: {sm.num_examples}",
        "",
        "## 1. Score Accuracy vs Human Labels",
        "",
        "| Metric | Overall (0–100) | Overall (1–5) |",
        "| --- | ---: | ---: |",
        f"| MAE | {ov.mae:.2f} | {sm.overall_1_5.mae:.3f} |",
        f"| RMSE | {ov.rmse:.2f} | {sm.overall_1_5.rmse:.3f} |",
        f"| Bias (AI - Human) | {ov.bias:+.2f} | {sm.overall_1_5.bias:+.3f} |",
        f"| Pearson r | {_fmt_opt(ov.pearson_r)} | {_fmt_opt(sm.overall_1_5.pearson_r)} |",
        f"| Spearman rho | {_fmt_opt(ov.spearman_rho)} | {_fmt_opt(sm.overall_1_5.spearman_rho)} |",
        f"| Critical Flag Precision / Recall | {_fmt_pct(sm.flag_precision)} / {_fmt_pct(sm.flag_recall)} | — |",
        "",
        "### Per-Dimension Breakdown (1–5 scale)",
        "",
        "| Dimension | MAE | Bias | Exact | Within ±1 | Spearman | QWK |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dim in DEFAULT_RUBRIC:
        if dim not in sm.per_dimension:
            continue
        m = sm.per_dimension[dim]
        lines.append(
            f"| {dim.value} | {m.mae:.3f} | {m.bias:+.3f} | {_fmt_pct(m.exact_match_rate)} | "
            f"{_fmt_pct(m.within_one_rate)} | {_fmt_opt(m.spearman_rho)} | {_fmt_opt(m.qwk)} |"
        )
    lines.extend(
        [
            "",
            f"- **Mean Dimension MAE**: {sm.mean_dimension_mae:.3f}",
            f"- **Mean Dimension QWK**: {_fmt_opt(sm.mean_dimension_qwk)}",
            "",
            "## 2. Reason Quality & Judge Evals",
            "",
            "| Criterion | Mean Score |",
            "| --- | ---: |",
            f"| Evidence Grounding Rate | {_fmt_pct(report.mean_evidence_grounding)} |",
            f"| Score–Reason Consistency | {_fmt_pct(report.mean_score_reason_consistency)} |",
            f"| Rubric Coverage Rate | {_fmt_pct(report.mean_rubric_coverage)} |",
            f"| Specificity | {_fmt_pct(report.mean_specificity)} |",
            f"| Actionability | {_fmt_pct(report.mean_actionability)} |",
            f"| Overall Reason Quality | {_fmt_pct(report.mean_overall_reason_quality)} |",
            f"| Judge Mean Score (1–5) | {_fmt_opt(report.mean_judge_score, 2)} |",
            f"| Judge Pass Rate | {_fmt_pct(report.judge_pass_rate)} |",
        ]
    )
    if report.repeatability_max_diff_100 is not None:
        lines.append(
            f"| Repeatability Max Drift (0–100) | {report.repeatability_max_diff_100:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Per-Dialog Error Analysis",
            "",
            "| Dialog ID | AI | Human | |Err| | Grounding | Judge | Verdict | Flags (AI) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for rec in report.examples:
        jscore = (
            f"{rec.judge_result.overall_judge_score:.2f}"
            if rec.judge_result
            else "n/a"
        )
        verdict = rec.judge_result.verdict if rec.judge_result else "n/a"
        flags = ", ".join(rec.score_result.critical_flags) or "—"
        lines.append(
            f"| `{rec.dialog_id}` | {rec.ai_overall_100:.1f} | {rec.human_overall_100:.1f} | "
            f"{rec.overall_abs_error_100:.1f} | {_fmt_pct(rec.reason_eval.evidence_grounding_rate)} | "
            f"{jscore} | {verdict} | {flags} |"
        )

    if report.worst_examples:
        lines.extend(
            [
                "",
                "### Largest Score Gaps to Inspect",
                "",
            ]
        )
        rec_map = {r.dialog_id: r for r in report.examples}
        for did in report.worst_examples:
            rec = rec_map[did]
            dim_str = ", ".join(
                f"{d.value}:{err:+d}" for d, err in rec.dimension_errors.items() if err != 0
            ) or "exact match"
            lines.append(
                f"- **`{did}`** (AI {rec.ai_overall_100:.1f} vs Human {rec.human_overall_100:.1f}, "
                f"diffs: {dim_str})"
            )
            lines.append(f"  - *Human note*: {rec.human_label.overall_reason}")
            lines.append(f"  - *AI reason*: {rec.score_result.overall_reason}")

    return "\n".join(lines) + "\n"
