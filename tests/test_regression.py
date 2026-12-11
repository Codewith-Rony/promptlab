"""Tests for regression runner, run comparison, analytics, and CSV reports."""

from __future__ import annotations

from pathlib import Path

from analytics.dashboard_metrics import (
    build_category_performance_df,
    compute_dashboard_kpis,
)
from analytics.report_generator import generate_markdown_report, generate_run_csv_bytes
from datasets.dataset_manager import DatasetManager
from regression.comparison import compare_runs
from regression.regression_runner import RegressionRunner


def test_regression_suite_comparison_and_reports(tmp_path: Path) -> None:
    ds_mgr = DatasetManager()
    subset = ds_mgr.load_cases()[:10]
    runner = RegressionRunner(runs_dir=tmp_path / "runs")

    baseline = runner.run_suite(
        cases=subset,
        provider_name="offline_demo",
        model_name="demo-grounded-responder",
        run_name="Grounded Baseline",
    )
    candidate = runner.run_suite(
        cases=subset,
        provider_name="offline_demo",
        model_name="demo-hallucination-prone",
        run_name="Hallucination Prone Candidate",
    )

    assert baseline.summary.total_cases == 10
    assert baseline.summary.average_latency_ms is None
    assert baseline.summary.pass_rate > candidate.summary.pass_rate

    diff = compare_runs(baseline, candidate)
    assert diff.regressed_count >= 1
    assert diff.pass_rate_delta < 0
    assert not diff.to_dataframe().empty

    # Verify re-run reproducibility of exact case IDs
    rerun = runner.rerun_previous(
        previous_run_id=baseline.run_id,
        dataset_manager=ds_mgr,
    )
    assert rerun.case_ids == baseline.case_ids
    assert rerun.summary.average_score == baseline.summary.average_score

    # Verify analytics & reports
    kpis = compute_dashboard_kpis([baseline, candidate])
    assert kpis.total_runs == 2
    assert kpis.total_evaluations == 20
    assert kpis.average_measured_latency_ms is None

    cat_df = build_category_performance_df([baseline])
    assert not cat_df.empty

    csv_bytes = generate_run_csv_bytes(candidate)
    assert b"case_id" in csv_bytes
    md_report = generate_markdown_report(candidate)
    assert "Hallucination Prone Candidate" in md_report
