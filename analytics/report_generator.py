"""CSV and Markdown evaluation report generation for PromptLab."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import pandas as pd

from analytics.dashboard_metrics import (
    build_category_performance_df,
    build_results_dataframe,
    compute_dashboard_kpis,
)
from config.settings import get_settings
from regression.comparison import RunComparisonReport
from regression.regression_runner import EvaluationRun
from utils.data_loader import dataframe_to_csv_bytes


def generate_run_csv_bytes(run: EvaluationRun) -> bytes:
    """Generate downloadable CSV bytes for a single evaluation run."""
    df = build_results_dataframe([run])
    return dataframe_to_csv_bytes(df)


def generate_all_runs_csv_bytes(runs: List[EvaluationRun]) -> bytes:
    """Generate downloadable CSV bytes covering all historical evaluation runs."""
    df = build_results_dataframe(runs)
    return dataframe_to_csv_bytes(df)


def generate_regression_csv_bytes(report: RunComparisonReport) -> bytes:
    """Generate downloadable CSV bytes for a baseline vs candidate regression diff."""
    return dataframe_to_csv_bytes(report.to_dataframe())


def generate_markdown_report(run: EvaluationRun) -> str:
    """Generate a structured Markdown summary report for an evaluation run."""
    kpis = compute_dashboard_kpis([run])
    cat_df = build_category_performance_df([run])
    failed_rows = [r for r in run.results if not r.get("passed", False)]

    mode_label = (
        "Offline Demonstration Mode (deterministic local fixture, not a live LLM)"
        if run.is_offline_demo
        else "Live LLM API Execution"
    )
    latency_display = (
        f"{kpis.average_measured_latency_ms:.2f} ms ({kpis.measured_latency_samples} measured calls)"
        if kpis.average_measured_latency_ms is not None
        else "Not measured (offline demonstration mode)"
    )

    lines = [
        f"# PromptLab Evaluation Report: {run.run_name}",
        "",
        f"- **Run ID**: `{run.run_id}`",
        f"- **Timestamp (UTC)**: `{run.created_at}`",
        f"- **Provider / Model**: `{run.provider_name}/{run.model_name}`",
        f"- **Execution Mode**: {mode_label}",
        f"- **Pass Threshold**: `{run.pass_threshold:.2f}`",
        "",
        "## Summary Metrics",
        "",
        f"- **Total Cases**: {kpis.total_evaluations}",
        f"- **Passed**: {kpis.passed_cases}",
        f"- **Failed**: {kpis.failed_cases}",
        f"- **Pass Rate**: {kpis.overall_pass_rate:.1%}",
        f"- **Average Heuristic Score**: {kpis.average_score:.4f}",
        f"- **Average Measured Latency**: {latency_display}",
        "",
        "## Criterion Averages (Deterministic Heuristics)",
        "",
        "| Criterion | Average Score |",
        "| --- | ---: |",
    ]

    for criterion, avg_val in run.summary.criteria_averages.items():
        lines.append(f"| {criterion} | {avg_val:.4f} |")

    lines.extend(["", "## Performance by Category", ""])
    if not cat_df.empty:
        lines.append("| Category | Cases | Passed | Failed | Pass Rate | Avg Score |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for _, row in cat_df.iterrows():
            lines.append(
                f"| {row['category']} | {int(row['cases'])} | {int(row['passed'])} | "
                f"{int(row['failed'])} | {row['pass_rate']:.1%} | {row['avg_score']:.4f} |"
            )

    lines.extend(["", "## Failed Cases Breakdown", ""])
    if not failed_rows:
        lines.append("No failed cases in this run.")
    else:
        lines.append("| Case ID | Category | Score | Failed Checks | Failure Summary |")
        lines.append("| --- | --- | ---: | --- | --- |")
        for row in failed_rows:
            checks = ", ".join(row.get("failed_checks") or [])
            summary = str(row.get("failure_summary") or "").replace("|", "/")
            lines.append(
                f"| {row.get('case_id')} | {row.get('category')} | "
                f"{float(row.get('overall_heuristic_score', 0.0)):.4f} | {checks} | {summary[:140]} |"
            )

    lines.extend(
        [
            "",
            "---",
            "*Note: Deterministic heuristic scores evaluate lexical grounding, structural "
            "constraints, numeric consistency, and negation polarity. They do not detect "
            "every semantic hallucination without reference context or LLM/human review.*",
        ]
    )
    return "\n".join(lines)


def save_report_files(
    run: EvaluationRun,
    output_dir: Optional[Path] = None,
    filename_prefix: Optional[str] = None,
) -> tuple[Path, Path]:
    """Write CSV and Markdown reports for ``run`` to ``output_dir``."""
    settings = get_settings()
    target_dir = output_dir or settings.reports_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    prefix = filename_prefix or run.run_id

    csv_path = target_dir / f"{prefix}.csv"
    md_path = target_dir / f"{prefix}.md"

    csv_path.write_bytes(generate_run_csv_bytes(run))
    md_path.write_text(generate_markdown_report(run), encoding="utf-8")
    return csv_path, md_path
