# PromptLab

**LLM Prompt Engineering, Experimentation & Evaluation Platform**

## Project Overview

PromptLab is a modular Python platform for engineering, versioning, comparing, evaluating, and regression-testing Large Language Model (LLM) prompts. It combines deterministic automated evaluation heuristics, structured hallucination and failure checks, optional LLM-as-a-judge scoring, curated evaluation datasets, reproducible regression testing, and a Streamlit analytics interface.

## Problem Statement

Prompt engineering in production AI systems frequently relies on ad-hoc manual inspection. Small prompt edits or model upgrades can silently introduce regressions: formatting breakage (invalid JSON), omitted required information, reversed negations against reference context, or fabricated numerical claims when context is incomplete. PromptLab addresses this by separating deterministic verification from subjective scoring, recording reproducible evaluation runs, and surfacing exact failure evidence.

## Features

- **Prompt Playground & Versioning**: Edit system and user prompts with `{{variable}}` template placeholders, validate inputs, execute prompts, inspect deterministic scores and failure checks, save numbered prompt versions, and view unified diffs across versions.
- **Model Comparison**: Submit the same prompt to multiple configured OpenAI, Google Gemini, or Offline Demonstration profiles; inspect generated responses, actual measured API latency, reported token usage, and evaluation scores side by side.
- **Response Evaluation Engine**: Scores responses across 6 configurable criteria (`relevance`, `factual_correctness`, `completeness`, `instruction_following`, `consistency`, `response_clarity`) with clear separation between deterministic heuristics and optional LLM-as-a-judge output.
- **Hallucination & Failure Analysis**: Inspectable checks for unsupported factual claims, context contradictions, missing required information, incorrect formatting, instruction violations, and internal inconsistency.
- **Evaluation Dataset Management**: Full CRUD, filtering, JSON import/export, and failure-to-regression-case promotion backed by 28 curated sample evaluation cases across diverse domains.
- **Regression Testing**: Reproducible suite execution, baseline vs. candidate run comparison (`regressed`, `improved`, `unchanged`), score delta visualization, and failed test-case CSV export.
- **Analytics Dashboard & Reports**: KPI cards, category/model breakdowns, historical trends, measured latency charts (only shown when real API calls occur), and downloadable CSV/Markdown reports.

## Architecture

```text
promptlab/
├── app.py                        # Streamlit entry point & sidebar navigation
├── requirements.txt              # Python dependencies
├── README.md                     # Documentation
├── .env.example                  # Environment variable template
├── config/
│   └── settings.py               # Environment loading & runtime configuration
├── providers/
│   ├── base_provider.py          # Abstract provider interface & response schema
│   ├── openai_provider.py        # Live OpenAI Chat Completions integration
│   ├── gemini_provider.py        # Live Google Gemini integration
│   ├── offline_provider.py       # Deterministic local offline demonstration responder
│   └── provider_registry.py      # Unified model/profile lookup and invocation
├── prompt_engine/
│   ├── prompt_manager.py         # Prompt template rendering, validation, multi-model dispatch
│   └── prompt_versioning.py      # Version persistence & unified diff comparison
├── evaluation/
│   ├── evaluation_engine.py      # Unified heuristic + failure + optional judge pipeline
│   ├── scoring.py                # Deterministic scoring formulas & weight normalization
│   ├── hallucination_checks.py   # Six inspectable hallucination & failure detectors
│   └── judge.py                  # Optional live LLM-as-a-judge scorer
├── datasets/
│   ├── dataset_manager.py        # Dataset CRUD, filtering, import/export, failure promotion
│   └── sample_cases.json         # 28 curated evaluation test cases
├── regression/
│   ├── regression_runner.py      # Reproducible suite execution, persistence, failure export
│   └── comparison.py             # Baseline vs. candidate regression diff engine
├── analytics/
│   ├── dashboard_metrics.py      # KPI, category, model, latency, and trend aggregations
│   └── report_generator.py       # CSV and Markdown evaluation report builders
├── ui/
│   └── pages.py                  # Streamlit view renderers separated from business logic
├── utils/
│   ├── logger.py                 # Structured console + file logging
│   └── data_loader.py            # Safe JSON/CSV I/O and UTC timestamp helpers
└── tests/
    ├── conftest.py               # Pytest path configuration
    ├── test_datasets.py          # Dataset validation & CRUD tests
    ├── test_evaluation.py        # Hallucination check & engine tests
    ├── test_prompt_engine.py     # Prompt templates, providers & versioning tests
    ├── test_regression.py        # Regression runner, comparison & report tests
    └── test_scoring.py           # Heuristic scoring formula tests
```

## Evaluation Methodology

PromptLab separates **deterministic heuristic evaluation** from **optional LLM-as-a-judge scoring**:

1. **Deterministic Failure & Hallucination Checks (`evaluation/hallucination_checks.py`)**:
   - `unsupported_factual_claims`: Extracts specific numbers, percentages, currency amounts, and capitalized proper entities from the response and checks whether they appear in `reference_context`, `expected_answer`, or `user_input`. When `must_acknowledge_uncertainty` is enabled, flags responses that fabricate numbers instead of abstaining.
   - `context_contradictions`: Checks overlapping context/response sentences for negation-polarity flips, antonym conflicts (e.g., `enabled` vs. `disabled`), and numeric-unit mismatches (e.g., `45 seconds` vs. `90 seconds`).
   - `missing_required_information`: Verifies `must_include` keywords, `required_json_keys`, and core concept coverage from `expected_answer`.
   - `incorrect_formatting`: Validates JSON parseability, Markdown bullet/numbered lists, Markdown tables, single-sentence constraints, `min_words` / `max_words` bounds, and regex patterns.
   - `instruction_violation`: Checks `must_exclude` forbidden terms, abstention compliance, and explicit JSON-only system rules.
   - `internal_inconsistency`: Detects duplicate repeated sentences, internal self-contradictions across response sentences, and divergence across peer responses when supplied.
2. **Optional LLM-as-a-Judge (`evaluation/judge.py`)**:
   - Executes **only** when explicitly enabled and a live OpenAI or Gemini API key is configured.
   - Never simulated in offline mode; returns `status="unavailable"` when credentials are absent.
   - Judge scores and rationales are stored separately (`llm_judge`) from deterministic heuristic scores.

## Scoring Calculations

Each criterion is scored deterministically on `[0.0, 1.0]` in `evaluation/scoring.py`:

- **`relevance`** (default weight `0.18`): Token recall against `user_input` and `expected_answer`, boosted by context token precision when `reference_context` is supplied.
- **`factual_correctness`** (default weight `0.24`): Token grounding overlap against `reference_context` and `expected_answer`, minus penalties for `unsupported_factual_claims` (`-0.45` critical / `-0.25` warning) and `context_contradictions` (`-0.50`). Returns a neutral `0.70` baseline with an explanatory note when no ground-truth reference is supplied.
- **`completeness`** (default weight `0.18`): Ratio of satisfied `must_include` items, populated `required_json_keys`, and `expected_answer` token coverage.
- **`instruction_following`** (default weight `0.20`): Starts at `1.0` and deducts penalties for `incorrect_formatting` and `instruction_violation` findings.
- **`consistency`** (default weight `0.10`): Starts at `1.0` and deducts penalties for `internal_inconsistency` and context conflicts.
- **`response_clarity`** (default weight `0.10`): Evaluates valid non-empty JSON structure (when JSON is requested) or prose readability (word count, average sentence length, absence of excessive uppercase or repeated consecutive tokens).

The overall score is the normalized weighted sum across all 6 criteria. A test case **passes** when `overall_heuristic_score >= pass_threshold` (default `0.70`) and no critical failure finding is triggered (configurable via `ScoringConfig`).

## API Configuration

Configure credentials using environment variables or a `.env` file inside `promptlab/` (see `.env.example`):

```bash
OPENAI_API_KEY=your_openai_key_here
GEMINI_API_KEY=your_gemini_key_here
PROMPTLAB_DEFAULT_OPENAI_MODEL=gpt-4o-mini
PROMPTLAB_DEFAULT_GEMINI_MODEL=gemini-4-hydrogen
PROMPTLAB_PASS_THRESHOLD=0.70
```

Never commit `.env` or API keys to source control. If a selected provider lacks a key or returns an API error (authentication, rate limit, timeout), PromptLab logs the error and displays it cleanly without fabricating responses or metrics.

## Offline Demonstration Mode

When API credentials are unavailable, PromptLab automatically defaults to **Offline Demonstration Mode** (`providers/offline_provider.py`). It exposes three deterministic local responder profiles so every workflow can be exercised end-to-end without network access or API keys:

- `demo-grounded-responder`: Follows supplied context, expected criteria, and format constraints.
- `demo-concise-responder`: Produces overly terse answers to demonstrate completeness failures.
- `demo-hallucination-prone`: Injects ungrounded figures, negation flips, or format violations to demonstrate hallucination detection and regression diffs.

In Offline Demonstration Mode, `is_offline_demo` is `True` and `latency_ms` and `token_usage` remain `None` (never fabricated).

## Installation

```bash
cd promptlab
pip install -r requirements.txt
```

## Execution

Launch the Streamlit web application from inside `promptlab/`:

```bash
cd promptlab
python -m streamlit run app.py
```

Or from the parent directory:

```bash
python -m streamlit run promptlab/app.py
```

## Testing

Run the automated Pytest suite:

```bash
python -m pytest promptlab/tests -v
```

## Limitations

- **Heuristic Scope**: Deterministic checks rely on lexical overlap, regex extraction, numeric-unit pairing, and negation-word polarity. They **cannot** detect every semantic hallucination, subtle paraphrase distortion, or world-knowledge falsehood outside supplied `reference_context` or `expected_answer`.
- **Offline Demo Scope**: Offline demonstration profiles are local deterministic test fixtures designed to exercise the evaluation and regression pipeline; they do not represent real LLM reasoning capabilities or API latencies.
- **Subjective Judging**: Optional LLM-as-a-judge requires live API credentials and introduces judge-model cost and latency when enabled.

## Future Improvements

- Embedding-based semantic similarity and NLI (Natural Language Inference) entailment scoring for deeper paraphrase verification.
- Asynchronous concurrent execution (`asyncio`) for large multi-model regression suites.
- SQLite / PostgreSQL backend option alongside JSON persistence for multi-user teams.
- CI/CD GitHub Actions integration to block prompt PRs on regression threshold violations.
