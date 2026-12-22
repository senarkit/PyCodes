"""High-level dialog scoring orchestrator and JSONL I/O utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Mapping, Optional, Sequence

from .providers import ScoringProvider, get_provider
from .rubric import DEFAULT_RUBRIC, compute_weighted_overall
from .schemas import Dialog, DimensionName, GoldenExample, RubricCriterion, ScoreResult


class DialogScorer:
    """Scores single or batched human-agent dialogs with a pluggable provider."""

    def __init__(
        self,
        provider: Optional[ScoringProvider] = None,
        provider_name: str = "heuristic",
        model: Optional[str] = None,
        rubric: Mapping[DimensionName, RubricCriterion] = DEFAULT_RUBRIC,
    ) -> None:
        self.provider = provider or get_provider(provider_name, model=model)
        self.rubric = rubric

    def score(self, dialog: Dialog) -> ScoreResult:
        """Score one dialog and guarantee weighted overall score matches dimensions."""
        result = self.provider.score_dialog(dialog, rubric=self.rubric)
        expected_1_5, expected_100 = compute_weighted_overall(
            result.dimension_scores, self.rubric
        )
        if (
            abs(result.overall_score_1_5 - expected_1_5) > 1e-3
            or abs(result.overall_score_100 - expected_100) > 1e-2
        ):
            result = result.model_copy(
                update={
                    "overall_score_1_5": expected_1_5,
                    "overall_score_100": expected_100,
                }
            )
        return result

    def score_batch(self, dialogs: Sequence[Dialog]) -> List[ScoreResult]:
        """Score a sequence of dialogs."""
        return [self.score(dialog) for dialog in dialogs]


def load_dialogs_jsonl(path: str | Path) -> List[Dialog]:
    """Load Dialog records from a JSONL file."""
    dialogs: List[Dialog] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            data = json.loads(stripped)
            if "dialog" in data and isinstance(data["dialog"], dict):
                data = data["dialog"]
            dialogs.append(Dialog.model_validate(data))
    return dialogs


def load_golden_jsonl(path: str | Path) -> List[GoldenExample]:
    """Load GoldenExample (dialog + human_label) records from a JSONL file."""
    examples: List[GoldenExample] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            examples.append(GoldenExample.model_validate(json.loads(stripped)))
    return examples


def write_results_jsonl(results: Iterable[ScoreResult], path: str | Path) -> Path:
    """Write ScoreResult records to a JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(result.model_dump_json() + "\n")
    return out_path
