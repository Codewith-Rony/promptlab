"""Regression comparison logic between baseline and candidate evaluation runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

import pandas as pd

from evaluation.scoring import CRITERIA_NAMES
from regression.regression_runner import EvaluationRun


@dataclass
class CaseDelta:
    """Case-level comparison between a baseline run and a candidate run."""

    case_id: str
    category: str
    status: str  # "regressed", "improved", "unchanged_pass", "unchanged_fail", "added", "removed"
    baseline_passed: bool | None
    candidate_passed: bool | None
    baseline_score: float | None
    candidate_score: float | None
    score_delta: float | None
    candidate_failed_checks: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize case delta to dictionary."""
        return asdict(self)


@dataclass
class RunComparisonReport:
    """Aggregate regression comparison between baseline and candidate runs."""

    baseline_run_id: str
    candidate_run_id: str
    baseline_model: str
    candidate_model: str
    pass_rate_delta: float
    average_score_delta: float
    regressed_count: int
    improved_count: int
    unchanged_count: int
    criteria_deltas: Dict[str, float]
    case_deltas: List[CaseDelta]
    baseline_execution_mode: str = "unknown"
    candidate_execution_mode: str = "unknown"

    def to_dataframe(self) -> pd.DataFrame:
        """Convert case-level comparison results to a pandas DataFrame."""
        df = pd.DataFrame([c.to_dict() for c in self.case_deltas])
        if not df.empty:
            df.insert(0, "candidate_mode", self.candidate_execution_mode)
            df.insert(0, "baseline_mode", self.baseline_execution_mode)
        return df


def compare_runs(
    baseline: EvaluationRun,
    candidate: EvaluationRun,
    regression_drop_threshold: float = 0.05,
) -> RunComparisonReport:
    """Compare a candidate run against a baseline run to surface regressions.

    A case is marked ``regressed`` if it transitioned from passed -> failed, or
    if its overall heuristic score dropped by at least ``regression_drop_threshold``.
    """
    base_map = {str(r["case_id"]): r for r in baseline.results}
    cand_map = {str(r["case_id"]): r for r in candidate.results}

    ordered_ids = list(dict.fromkeys([*base_map.keys(), *cand_map.keys()]))
    deltas: List[CaseDelta] = []

    regressed_count = 0
    improved_count = 0
    unchanged_count = 0

    for cid in ordered_ids:
        b = base_map.get(cid)
        c = cand_map.get(cid)

        if b is None and c is not None:
            deltas.append(
                CaseDelta(
                    case_id=cid,
                    category=str(c.get("category") or "general"),
                    status="added",
                    baseline_passed=None,
                    candidate_passed=bool(c.get("passed")),
                    baseline_score=None,
                    candidate_score=float(c.get("overall_heuristic_score", 0.0)),
                    score_delta=None,
                    candidate_failed_checks=list(c.get("failed_checks") or []),
                )
            )
            continue

        if b is not None and c is None:
            deltas.append(
                CaseDelta(
                    case_id=cid,
                    category=str(b.get("category") or "general"),
                    status="removed",
                    baseline_passed=bool(b.get("passed")),
                    candidate_passed=None,
                    baseline_score=float(b.get("overall_heuristic_score", 0.0)),
                    candidate_score=None,
                    score_delta=None,
                )
            )
            continue

        assert b is not None and c is not None
        b_pass = bool(b.get("passed"))
        c_pass = bool(c.get("passed"))
        b_score = float(b.get("overall_heuristic_score", 0.0))
        c_score = float(c.get("overall_heuristic_score", 0.0))
        delta = round(c_score - b_score, 4)

        if (b_pass and not c_pass) or (delta <= -abs(regression_drop_threshold)):
            status = "regressed"
            regressed_count += 1
        elif (not b_pass and c_pass) or (delta >= abs(regression_drop_threshold)):
            status = "improved"
            improved_count += 1
        else:
            status = "unchanged_pass" if c_pass else "unchanged_fail"
            unchanged_count += 1

        deltas.append(
            CaseDelta(
                case_id=cid,
                category=str(c.get("category") or b.get("category") or "general"),
                status=status,
                baseline_passed=b_pass,
                candidate_passed=c_pass,
                baseline_score=b_score,
                candidate_score=c_score,
                score_delta=delta,
                candidate_failed_checks=list(c.get("failed_checks") or []),
            )
        )

    criteria_deltas: Dict[str, float] = {}
    for criterion in CRITERIA_NAMES:
        b_val = baseline.summary.criteria_averages.get(criterion, 0.0)
        c_val = candidate.summary.criteria_averages.get(criterion, 0.0)
        criteria_deltas[criterion] = round(c_val - b_val, 4)

    return RunComparisonReport(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        baseline_model=f"{baseline.provider_name}/{baseline.model_name}",
        candidate_model=f"{candidate.provider_name}/{candidate.model_name}",
        pass_rate_delta=round(candidate.summary.pass_rate - baseline.summary.pass_rate, 4),
        average_score_delta=round(
            candidate.summary.average_score - baseline.summary.average_score, 4
        ),
        regressed_count=regressed_count,
        improved_count=improved_count,
        unchanged_count=unchanged_count,
        criteria_deltas=criteria_deltas,
        case_deltas=deltas,
        baseline_execution_mode="offline_demo" if baseline.is_offline_demo else "live_api",
        candidate_execution_mode="offline_demo" if candidate.is_offline_demo else "live_api",
    )
