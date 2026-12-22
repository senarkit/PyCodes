"""One-command demo: score golden customer support dialogs and run full evals."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dialog_scoring import (  # noqa: E402
    DialogScorer,
    EvalRunner,
    load_golden_jsonl,
    render_markdown_report,
)


def main() -> None:
    golden_path = ROOT / "data" / "golden_dialogs.jsonl"
    examples = load_golden_jsonl(golden_path)

    scorer = DialogScorer(provider_name="heuristic")
    runner = EvalRunner(scorer=scorer)
    report = runner.run(
        examples,
        repeatability_runs=3,
        repeatability_sample_size=4,
    )

    print(render_markdown_report(report))

    # Print one detailed scorecard example with evidence quotes
    sample_rec = report.examples[1]  # compliance breach example (dlg_002)
    print("=" * 72)
    print(f"SAMPLE DETAILED SCORECARD: {sample_rec.dialog_id}")
    print("=" * 72)
    sr = sample_rec.score_result
    print(f"Overall: {sr.overall_score_100:.1f}/100 ({sr.overall_score_1_5:.2f}/5)")
    print(f"Flags:   {sr.critical_flags}")
    print(f"Reason:  {sr.overall_reason}\n")
    for dim, ds in sr.dimension_scores.items():
        print(f"- {dim.value.upper()} ({ds.score}/5): {ds.reason}")
        for ev in ds.evidence:
            print(f'    [Turn {ev.turn_index} | {ev.speaker}] "{ev.quote}"')
    if sample_rec.judge_result:
        jr = sample_rec.judge_result
        print(
            f"\nJudge Verdict: {jr.verdict.upper()} ({jr.overall_judge_score:.2f}/5) — "
            f"{jr.critique}"
        )


if __name__ == "__main__":
    main()
