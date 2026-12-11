"""Dashboard metrics aggregation across evaluation runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

from evaluation.scoring import CRITERIA_NAMES
from regression.regression_runner import EvaluationRun


@dataclass
class DashboardKPIs:
    """Top-level KPI summary computed from stored evaluation runs."""

    total_runs: int
    total_evaluations: int
    passed_cases: int
    failed_cases: int
    overall_pass_rate: float
    average_score: float
    measured_latency_samples: int
    average_measured_latency_ms: Optional[float]


def compute_dashboard_kpis(runs: List[EvaluationRun]) -> DashboardKPIs:
    """Aggregate KPI metrics across all recorded runs (or empty defaults)."""
    if not runs:
        return DashboardKPIs(
            total_runs=0,
            total_evaluations=0,
            passed_cases=0,
            failed_cases=0,
            overall_pass_rate=0.0,
            average_score=0.0,
            measured_latency_samples=0,
            average_measured_latency_ms=None,
        )

    all_results = [res for run in runs for res in run.results]
    total_evals = len(all_results)
    passed = sum(1 for r in all_results if r.get("passed", False))
    failed = total_evals - passed
    pass_rate = round(passed / total_evals, 4) if total_evals else 0.0
    avg_score = (
        round(
            sum(float(r.get("overall_heuristic_score", 0.0)) for r in all_results)
            / total_evals,
            4,
        )
        if total_evals
        else 0.0
    )

    latencies = [
        float(r["latency_ms"])
        for r in all_results
        if r.get("latency_ms") is not None
    ]
    avg_latency = (
        round(sum(latencies) / len(latencies), 2) if latencies else None
    )

    return DashboardKPIs(
        total_runs=len(runs),
        total_evaluations=total_evals,
        passed_cases=passed,
        failed_cases=failed,
        overall_pass_rate=pass_rate,
        average_score=avg_score,
        measured_latency_samples=len(latencies),
        average_measured_latency_ms=avg_latency,
    )


def build_results_dataframe(runs: List[EvaluationRun]) -> pd.DataFrame:
    """Flatten all case-level evaluation results across runs into a DataFrame."""
    rows: List[Dict[str, object]] = []
    for run in runs:
        for res in run.results:
            scores = res.get("heuristic_scores") or {}
            tokens = res.get("token_usage") or {}
            row: Dict[str, object] = {
                "run_id": run.run_id,
                "run_name": run.run_name,
                "created_at": run.created_at,
                "case_id": res.get("case_id"),
                "category": res.get("category"),
                "provider": res.get("provider_name"),
                "model": res.get("model_name"),
                "model_label": f"{res.get('provider_name')}/{res.get('model_name')}",
                "is_offline_demo": bool(res.get("is_offline_demo", False)),
                "passed": bool(res.get("passed", False)),
                "overall_score": float(res.get("overall_heuristic_score", 0.0)),
                "latency_ms": res.get("latency_ms"),
                "total_tokens": tokens.get("total_tokens")
                if isinstance(tokens, dict)
                else None,
                "failed_checks": ", ".join(res.get("failed_checks") or []),
                "failure_summary": res.get("failure_summary", ""),
            }
            for criterion in CRITERIA_NAMES:
                row[criterion] = float(scores.get(criterion, 0.0))
            rows.append(row)
    return pd.DataFrame(rows)


def build_category_performance_df(runs: List[EvaluationRun]) -> pd.DataFrame:
    """Aggregate pass rate and average score grouped by evaluation category."""
    df = build_results_dataframe(runs)
    if df.empty:
        return pd.DataFrame(
            columns=["category", "cases", "passed", "failed", "pass_rate", "avg_score"]
        )

    grouped = (
        df.groupby("category", as_index=False)
        .agg(
            cases=("case_id", "count"),
            passed=("passed", "sum"),
            avg_score=("overall_score", "mean"),
        )
        .sort_values("avg_score", ascending=False)
    )
    grouped["failed"] = grouped["cases"] - grouped["passed"]
    grouped["pass_rate"] = (grouped["passed"] / grouped["cases"]).round(4)
    grouped["avg_score"] = grouped["avg_score"].round(4)
    return grouped[["category", "cases", "passed", "failed", "pass_rate", "avg_score"]]


def build_model_performance_df(runs: List[EvaluationRun]) -> pd.DataFrame:
    """Aggregate pass rate, average score, and measured latency by model."""
    df = build_results_dataframe(runs)
    if df.empty:
        return pd.DataFrame(
            columns=[
                "model_label",
                "is_offline_demo",
                "cases",
                "passed",
                "pass_rate",
                "avg_score",
                "avg_measured_latency_ms",
            ]
        )

    grouped = df.groupby(["model_label", "is_offline_demo"], as_index=False).agg(
        cases=("case_id", "count"),
        passed=("passed", "sum"),
        avg_score=("overall_score", "mean"),
        avg_measured_latency_ms=("latency_ms", "mean"),
    )
    grouped["pass_rate"] = (grouped["passed"] / grouped["cases"]).round(4)
    grouped["avg_score"] = grouped["avg_score"].round(4)
    grouped["avg_measured_latency_ms"] = grouped["avg_measured_latency_ms"].round(2)
    return grouped.sort_values("avg_score", ascending=False)


def build_historical_trends_df(runs: List[EvaluationRun]) -> pd.DataFrame:
    """Build chronological run-level trend DataFrame for charting."""
    if not runs:
        return pd.DataFrame(
            columns=[
                "run_id",
                "run_name",
                "created_at",
                "model_label",
                "execution_mode",
                "pass_rate",
                "average_score",
                "total_cases",
                "average_latency_ms",
            ]
        )

    ordered = sorted(runs, key=lambda r: r.created_at)
    rows = [
        {
            "run_id": r.run_id,
            "run_name": r.run_name,
            "created_at": r.created_at,
            "model_label": f"{r.provider_name}/{r.model_name}",
            "execution_mode": "Offline Demo" if r.is_offline_demo else "Live API",
            "pass_rate": r.summary.pass_rate,
            "average_score": r.summary.average_score,
            "total_cases": r.summary.total_cases,
            "average_latency_ms": r.summary.average_latency_ms,
        }
        for r in ordered
    ]
    return pd.DataFrame(rows)
