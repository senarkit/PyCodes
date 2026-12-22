"""Evaluation suite for AI dialog scores and rationales."""

from .judge import BaseReasonJudge, HeuristicReasonJudge, LLMReasonJudge
from .reason_evals import check_evidence_quote, evaluate_reason, evaluate_reasons_batch
from .runner import EvalRunner, render_markdown_report
from .score_metrics import (
    bias,
    compute_flag_precision_recall,
    evaluate_scores,
    mae,
    pearson_r,
    quadratic_weighted_kappa,
    rmse,
    spearman_rho,
)

__all__ = [
    "BaseReasonJudge",
    "EvalRunner",
    "HeuristicReasonJudge",
    "LLMReasonJudge",
    "bias",
    "check_evidence_quote",
    "compute_flag_precision_recall",
    "evaluate_reason",
    "evaluate_reasons_batch",
    "evaluate_scores",
    "mae",
    "pearson_r",
    "quadratic_weighted_kappa",
    "render_markdown_report",
    "rmse",
    "spearman_rho",
]
