# AI Dialog Scoring & Evaluation Suite

A pluggable, rubric-driven QA scoring and evaluation framework for **human–agent customer support dialogs**.

It runs **out of the box with zero API keys** using a deterministic heuristic baseline scorer and judge, and seamlessly swaps in **OpenAI / OpenAI-compatible**, **Google Gemini**, or **local Ollama** LLMs via environment variables — with no extra SDK dependencies beyond `pydantic`.

## Architecture

```text
Projects/AI-Dialog-Scoring/
├── data/
│   └── golden_dialogs.jsonl          # 12 labeled customer support dialogs (ground truth)
├── src/dialog_scoring/
│   ├── schemas.py                    # Pydantic v2 models (Dialog, ScoreResult, EvalReport...)
│   ├── rubric.py                     # Weighted QA scorecard rubric & scaling math
│   ├── prompts.py                    # Structured JSON prompts for scoring & LLM-as-a-judge
│   ├── scorer.py                     # DialogScorer orchestrator + JSONL I/O
│   ├── cli.py                        # CLI: list-rubric | score | eval
│   ├── providers/
│   │   ├── base.py                   # Abstract provider interface & JSON helpers
│   │   ├── heuristic.py              # Zero-key deterministic baseline scorer
│   │   ├── openai_provider.py        # OpenAI / Azure / Groq / vLLM adapter
│   │   ├── gemini_provider.py        # Google Gemini REST adapter
│   │   └── ollama_provider.py        # Local Ollama REST adapter
│   └── evals/
│       ├── score_metrics.py          # MAE, RMSE, Bias, Pearson, Spearman, QWK, flag P/R
│       ├── reason_evals.py           # Grounding, consistency, coverage, specificity, actionability
│       ├── judge.py                  # HeuristicReasonJudge & LLMReasonJudge
│       └── runner.py                 # EvalRunner, repeatability check & Markdown renderer
├── tests/                            # Unit & end-to-end tests (stdlib unittest / pytest)
└── run_demo.py                       # One-command demo
```

## Weighted QA Rubric (`customer_support_qa_v1`)

Each dimension is scored `1–5` with verbatim evidence quotes from the transcript and combined into a weighted overall score on both `1–5` and `0–100` scales.

| Dimension | Weight | Focus |
| --- | ---: | --- |
| `accuracy` | 25% | Policy/factual correctness, timelines, no contradictions |
| `resolution` | 25% | Issue resolved or tracked handoff + closure check |
| `empathy` | 20% | Warmth, acknowledgment, ownership, non-blaming tone |
| `clarity` | 15% | Concise, structured, jargon-free guidance |
| `compliance` | 15% | Verification & privacy (flags password/CVV/SSN requests) |

## Evaluation Suite (Score + Reason + Judge)

1. **Score Accuracy vs Human Labels**: `MAE`, `RMSE`, signed `Bias (AI - Human)`, `Pearson r`, `Spearman rho`, `Exact Match %`, `Within ±1 %`, `Quadratic Weighted Kappa (QWK)`, and critical-flag micro precision/recall.
2. **Reason Quality Evals** (automated, deterministic):
   - **Evidence Grounding**: verifies every quote actually appears in the referenced `turn_index` (`exact` / `normalized` / `fuzzy` / `missing`) and that `speaker` matches.
   - **Score–Reason Consistency**: flags numeric-vs-rationale polarity contradictions (e.g., a 5/5 score accompanied by `"misleading incorrect policy"`, while ignoring negated phrases like `"no compliance breach"`).
   - **Rubric Coverage**: ensures rationales address criterion signals and `overall_reason` covers all five dimensions.
   - **Specificity & Actionability**: checks turn citations, evidence density, length bounds, and coaching suggestions.
3. **Judge Critique**: pluggable `HeuristicReasonJudge` or `LLMReasonJudge` rating `grounding`, `score_alignment`, `completeness`, `actionability`, and `conciseness` (1–5) with a `pass` / `borderline` / `fail` verdict.
4. **Repeatability Check**: optionally re-scores a sample multiple times and reports max `0–100` drift.

## Quick Start

From `Projects/AI-Dialog-Scoring/`:

```bash
# Install (optional — only pydantic>=2.0 is required)
pip install -e .

# Run the one-command demo (scores golden dataset & prints full eval report)
python3 run_demo.py

# Run unit & end-to-end tests
python3 -m unittest discover -s tests -v
```

### CLI Usage

```bash
# Inspect the rubric
PYTHONPATH=src python3 -m dialog_scoring.cli list-rubric

# Score a JSONL file of dialogs
PYTHONPATH=src python3 -m dialog_scoring.cli score \
  --input data/golden_dialogs.jsonl \
  --provider heuristic \
  --output outputs/scores.jsonl

# Run full eval suite and save Markdown + JSON reports
PYTHONPATH=src python3 -m dialog_scoring.cli eval \
  --golden data/golden_dialogs.jsonl \
  --provider heuristic \
  --judge heuristic \
  --repeat-runs 3 \
  --report outputs/eval_report.md \
  --json-output outputs/eval_report.json
```

### Switching to an LLM Backend

Set the appropriate environment variables and pass `--provider` (and optionally `--judge`):

```bash
# OpenAI (or any OpenAI-compatible endpoint via OPENAI_BASE_URL)
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4o-mini"
PYTHONPATH=src python3 -m dialog_scoring.cli eval \
  --golden data/golden_dialogs.jsonl --provider openai --judge openai

# Google Gemini
export GEMINI_API_KEY="..."
export GEMINI_MODEL="gemini-2.0-flash"
PYTHONPATH=src python3 -m dialog_scoring.cli eval \
  --golden data/golden_dialogs.jsonl --provider gemini --judge gemini

# Local Ollama
export OLLAMA_HOST="http://localhost:11434"
export OLLAMA_MODEL="llama3.1"
PYTHONPATH=src python3 -m dialog_scoring.cli eval \
  --golden data/golden_dialogs.jsonl --provider ollama --judge ollama
```
