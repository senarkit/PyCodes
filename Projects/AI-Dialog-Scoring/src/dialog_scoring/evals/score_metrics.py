"""Pure-Python statistical metrics comparing AI dialog scores to human labels."""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from ..rubric import DEFAULT_RUBRIC, compute_weighted_overall
from ..schemas import (
    DimensionMetricSummary,
    DimensionName,
    GoldenExample,
    RubricCriterion,
    ScoreEvalSummary,
    ScoreResult,
)


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    _check_pairs(y_true, y_pred)
    return sum(abs(p - t) for t, p in zip(y_true, y_pred)) / len(y_true)


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    _check_pairs(y_true, y_pred)
    return math.sqrt(sum((p - t) ** 2 for t, p in zip(y_true, y_pred)) / len(y_true))


def bias(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Mean signed error (AI - human). Positive means AI scores higher than humans."""
    _check_pairs(y_true, y_pred)
    return sum(p - t for t, p in zip(y_true, y_pred)) / len(y_true)


def pearson_r(y_true: Sequence[float], y_pred: Sequence[float]) -> Optional[float]:
    _check_pairs(y_true, y_pred)
    n = len(y_true)
    if n < 2:
        return None
    mean_t = sum(y_true) / n
    mean_p = sum(y_pred) / n
    num = sum((t - mean_t) * (p - mean_p) for t, p in zip(y_true, y_pred))
    den_t = math.sqrt(sum((t - mean_t) ** 2 for t in y_true))
    den_p = math.sqrt(sum((p - mean_p) ** 2 for p in y_pred))
    if den_t == 0.0 or den_p == 0.0:
        return None
    return num / (den_t * den_p)


def _average_ranks(values: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(y_true: Sequence[float], y_pred: Sequence[float]) -> Optional[float]:
    _check_pairs(y_true, y_pred)
    if len(y_true) < 2:
        return None
    return pearson_r(_average_ranks(y_true), _average_ranks(y_pred))


def quadratic_weighted_kappa(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    min_rating: int = 1,
    max_rating: int = 5,
) -> Optional[float]:
    """Compute Quadratic Weighted Kappa (QWK) for ordinal integer ratings."""
    _check_pairs(y_true, y_pred)
    n = len(y_true)
    if n == 0:
        return None
    num_ratings = max_rating - min_rating + 1
    observed = [[0] * num_ratings for _ in range(num_ratings)]
    hist_true = [0] * num_ratings
    hist_pred = [0] * num_ratings

    for t, p in zip(y_true, y_pred):
        ti = max(min_rating, min(max_rating, int(round(t)))) - min_rating
        pi = max(min_rating, min(max_rating, int(round(p)))) - min_rating
        observed[ti][pi] += 1
        hist_true[ti] += 1
        hist_pred[pi] += 1

    num = 0.0
    den = 0.0
    denom_scale = float((num_ratings - 1) ** 2)
    for i in range(num_ratings):
        for j in range(num_ratings):
            w = ((i - j) ** 2) / denom_scale
            expected = (hist_true[i] * hist_pred[j]) / float(n)
            num += w * observed[i][j]
            den += w * expected

    if den == 0.0:
        return 1.0 if num == 0.0 else 0.0
    return 1.0 - (num / den)


def _summarize_series(
    name: str,
    y_true: Sequence[float],
    y_pred: Sequence[float],
    ordinal: bool = False,
) -> DimensionMetricSummary:
    exact = None
    within_one = None
    qwk = None
    if ordinal:
        exact = round(
            sum(1 for t, p in zip(y_true, y_pred) if int(round(t)) == int(round(p)))
            / len(y_true),
            4,
        )
        within_one = round(
            sum(1 for t, p in zip(y_true, y_pred) if abs(t - p) <= 1) / len(y_true),
            4,
        )
        qwk_raw = quadratic_weighted_kappa(
            [int(round(t)) for t in y_true],
            [int(round(p)) for p in y_pred],
        )
        qwk = round(qwk_raw, 4) if qwk_raw is not None else None

    pr = pearson_r(y_true, y_pred)
    sr = spearman_rho(y_true, y_pred)
    return DimensionMetricSummary(
        name=name,
        count=len(y_true),
        mae=round(mae(y_true, y_pred), 4),
        rmse=round(rmse(y_true, y_pred), 4),
        bias=round(bias(y_true, y_pred), 4),
        exact_match_rate=exact,
        within_one_rate=within_one,
        pearson_r=round(pr, 4) if pr is not None else None,
        spearman_rho=round(sr, 4) if sr is not None else None,
        qwk=qwk,
    )


def compute_flag_precision_recall(
    pairs: Sequence[Tuple[Sequence[str], Sequence[str]]],
) -> Tuple[Optional[float], Optional[float]]:
    """Micro-averaged precision and recall across expected vs predicted critical flags."""
    tp = 0
    fp = 0
    fn = 0
    for expected, predicted in pairs:
        exp_set = {f.strip().lower() for f in expected if f.strip()}
        pred_set = {f.strip().lower() for f in predicted if f.strip()}
        tp += len(exp_set & pred_set)
        fp += len(pred_set - exp_set)
        fn += len(exp_set - pred_set)
    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    return precision, recall


def evaluate_scores(
    score_results: Mapping[str, ScoreResult],
    golden_examples: Sequence[GoldenExample],
    rubric: Mapping[DimensionName, RubricCriterion] = DEFAULT_RUBRIC,
) -> ScoreEvalSummary:
    """Compare AI ScoreResults against human-labeled GoldenExamples."""
    if not golden_examples:
        raise ValueError("golden_examples must not be empty.")

    true_100: List[float] = []
    pred_100: List[float] = []
    true_1_5: List[float] = []
    pred_1_5: List[float] = []
    dim_pairs: Dict[DimensionName, Tuple[List[int], List[int]]] = {
        dim: ([], []) for dim in rubric
    }
    flag_pairs: List[Tuple[Sequence[str], Sequence[str]]] = []

    for ex in golden_examples:
        did = ex.dialog.dialog_id
        if did not in score_results:
            raise KeyError(f"Missing ScoreResult for dialog_id '{did}'.")
        res = score_results[did]
        h_1_5, h_100_computed = compute_weighted_overall(
            ex.human_label.dimension_scores, rubric
        )
        h_100 = (
            ex.human_label.overall_score_100
            if ex.human_label.overall_score_100 is not None
            else h_100_computed
        )

        true_100.append(h_100)
        pred_100.append(res.overall_score_100)
        true_1_5.append(h_1_5)
        pred_1_5.append(res.overall_score_1_5)
        flag_pairs.append((ex.human_label.expected_flags, res.critical_flags))

        for dim in rubric:
            if dim in ex.human_label.dimension_scores and dim in res.dimension_scores:
                dim_pairs[dim][0].append(ex.human_label.dimension_scores[dim])
                dim_pairs[dim][1].append(res.dimension_scores[dim].score)

    per_dim: Dict[DimensionName, DimensionMetricSummary] = {}
    for dim, (yt, yp) in dim_pairs.items():
        if yt:
            per_dim[dim] = _summarize_series(dim.value, yt, yp, ordinal=True)

    mean_dim_mae = (
        round(sum(m.mae for m in per_dim.values()) / len(per_dim), 4)
        if per_dim
        else 0.0
    )
    qwk_vals = [m.qwk for m in per_dim.values() if m.qwk is not None]
    mean_dim_qwk = round(sum(qwk_vals) / len(qwk_vals), 4) if qwk_vals else None
    precision, recall = compute_flag_precision_recall(flag_pairs)

    return ScoreEvalSummary(
        num_examples=len(golden_examples),
        overall_100=_summarize_series("overall_100", true_100, pred_100, ordinal=False),
        overall_1_5=_summarize_series("overall_1_5", true_1_5, pred_1_5, ordinal=False),
        per_dimension=per_dim,
        mean_dimension_mae=mean_dim_mae,
        mean_dimension_qwk=mean_dim_qwk,
        flag_recall=recall,
        flag_precision=precision,
    )


def _check_pairs(y_true: Sequence[float], y_pred: Sequence[float]) -> None:
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true and y_pred must have equal length ({len(y_true)} vs {len(y_pred)})."
        )
    if not y_true:
        raise ValueError("Metric inputs must not be empty.")
