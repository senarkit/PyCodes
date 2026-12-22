"""Command-line interface for scoring dialogs and running evaluations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from .evals import EvalRunner, HeuristicReasonJudge, LLMReasonJudge, render_markdown_report
from .providers import AVAILABLE_PROVIDERS, get_provider
from .rubric import DEFAULT_RUBRIC, format_rubric_for_prompt
from .scorer import (
    DialogScorer,
    load_dialogs_jsonl,
    load_golden_jsonl,
    write_results_jsonl,
)


def _cmd_rubric(_args: argparse.Namespace) -> int:
    print(format_rubric_for_prompt(DEFAULT_RUBRIC))
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    dialogs = load_dialogs_jsonl(args.input)
    scorer = DialogScorer(provider_name=args.provider, model=args.model)
    results = scorer.score_batch(dialogs)

    if args.output:
        out_path = write_results_jsonl(results, args.output)
        print(f"Scored {len(results)} dialog(s) -> {out_path}")
    else:
        for res in results:
            print(
                f"{res.dialog_id}: {res.overall_score_100:.1f}/100 "
                f"({res.overall_score_1_5:.2f}/5) | flags={res.critical_flags}"
            )
            print(f"  {res.overall_reason}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    examples = load_golden_jsonl(args.golden)
    scorer = DialogScorer(provider_name=args.provider, model=args.model)

    if args.judge == "heuristic":
        judge = HeuristicReasonJudge(rubric=scorer.rubric)
    else:
        judge_provider = get_provider(args.judge, model=args.judge_model)
        judge = LLMReasonJudge(judge_provider)

    runner = EvalRunner(scorer=scorer, judge=judge)
    report = runner.run(
        examples,
        repeatability_runs=args.repeat_runs,
        repeatability_sample_size=args.repeat_sample,
    )

    markdown = render_markdown_report(report)
    if args.report:
        out_path = Path(args.report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")
        print(f"Saved Markdown eval report -> {out_path}")
    if args.json_output:
        json_path = Path(args.json_output)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"Saved JSON eval report -> {json_path}")
    if not args.report and not args.json_output:
        print(markdown)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dialog-scoring",
        description="Score human-agent dialogs and evaluate AI scores & rationales.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rubric = sub.add_parser("list-rubric", help="Display the weighted QA rubric.")
    p_rubric.set_defaults(func=_cmd_rubric)

    p_score = sub.add_parser("score", help="Score dialogs from a JSONL file.")
    p_score.add_argument("--input", required=True, help="Path to dialogs JSONL file.")
    p_score.add_argument("--output", help="Optional path to write ScoreResult JSONL.")
    p_score.add_argument(
        "--provider",
        choices=AVAILABLE_PROVIDERS,
        default="heuristic",
        help="Scoring backend (default: heuristic).",
    )
    p_score.add_argument("--model", help="Optional model override for the provider.")
    p_score.set_defaults(func=_cmd_score)

    p_eval = sub.add_parser(
        "eval", help="Run score + reason + judge evals on a golden JSONL dataset."
    )
    p_eval.add_argument("--golden", required=True, help="Path to golden JSONL file.")
    p_eval.add_argument(
        "--provider",
        choices=AVAILABLE_PROVIDERS,
        default="heuristic",
        help="Scoring backend (default: heuristic).",
    )
    p_eval.add_argument("--model", help="Optional scoring model override.")
    p_eval.add_argument(
        "--judge",
        choices=AVAILABLE_PROVIDERS,
        default="heuristic",
        help="Judge backend for reason evaluation (default: heuristic).",
    )
    p_eval.add_argument("--judge-model", help="Optional judge model override.")
    p_eval.add_argument(
        "--repeat-runs",
        type=int,
        default=1,
        help="Number of repeated runs for repeatability drift check (default: 1).",
    )
    p_eval.add_argument(
        "--repeat-sample",
        type=int,
        default=3,
        help="Number of dialogs sampled for repeatability check (default: 3).",
    )
    p_eval.add_argument("--report", help="Output path for Markdown eval report.")
    p_eval.add_argument("--json-output", help="Output path for full JSON eval report.")
    p_eval.set_defaults(func=_cmd_eval)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
