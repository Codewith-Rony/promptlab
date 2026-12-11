"""Reproducible evaluation suite execution, persistence, and failure export."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from config.settings import get_settings
from datasets.dataset_manager import DatasetManager, EvaluationCase
from evaluation.evaluation_engine import EvaluationEngine, EvaluationResult
from evaluation.scoring import CRITERIA_NAMES, ScoringConfig
from providers.provider_registry import ProviderRegistry
from utils.data_loader import load_json, save_json, utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RunSummary:
    """Aggregate summary statistics for a single evaluation run."""

    total_cases: int
    passed_cases: int
    failed_cases: int
    pass_rate: float
    average_score: float
    measured_latency_count: int
    average_latency_ms: Optional[float]
    criteria_averages: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize summary to dictionary."""
        return asdict(self)


@dataclass
class EvaluationRun:
    """Persisted snapshot of a reproducible evaluation or regression run."""

    run_id: str
    run_name: str
    created_at: str
    provider_name: str
    model_name: str
    is_offline_demo: bool
    pass_threshold: float
    scoring_weights: Dict[str, float]
    case_ids: List[str]
    summary: RunSummary
    results: List[Dict[str, Any]]
    prompt_version_id: Optional[str] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serialize run record to JSON-compatible dictionary."""
        return {
            "run_id": self.run_id,
            "run_name": self.run_name,
            "created_at": self.created_at,
            "provider_name": self.provider_name,
            "model_name": self.model_name,
            "is_offline_demo": self.is_offline_demo,
            "pass_threshold": self.pass_threshold,
            "scoring_weights": dict(self.scoring_weights),
            "case_ids": list(self.case_ids),
            "summary": self.summary.to_dict(),
            "results": list(self.results),
            "prompt_version_id": self.prompt_version_id,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "EvaluationRun":
        """Reconstruct ``EvaluationRun`` from stored JSON payload."""
        summary_raw = payload.get("summary") or {}
        summary = RunSummary(
            total_cases=int(summary_raw.get("total_cases", 0)),
            passed_cases=int(summary_raw.get("passed_cases", 0)),
            failed_cases=int(summary_raw.get("failed_cases", 0)),
            pass_rate=float(summary_raw.get("pass_rate", 0.0)),
            average_score=float(summary_raw.get("average_score", 0.0)),
            measured_latency_count=int(summary_raw.get("measured_latency_count", 0)),
            average_latency_ms=summary_raw.get("average_latency_ms"),
            criteria_averages=dict(summary_raw.get("criteria_averages") or {}),
        )
        return cls(
            run_id=str(payload["run_id"]),
            run_name=str(payload.get("run_name") or payload["run_id"]),
            created_at=str(payload.get("created_at") or utc_now_iso()),
            provider_name=str(payload.get("provider_name") or "offline_demo"),
            model_name=str(payload.get("model_name") or "unknown"),
            is_offline_demo=bool(payload.get("is_offline_demo", False)),
            pass_threshold=float(payload.get("pass_threshold", 0.70)),
            scoring_weights=dict(payload.get("scoring_weights") or {}),
            case_ids=[str(x) for x in (payload.get("case_ids") or [])],
            summary=summary,
            results=list(payload.get("results") or []),
            prompt_version_id=payload.get("prompt_version_id"),
            notes=str(payload.get("notes") or ""),
        )


class RegressionRunner:
    """Executes dataset suites, persists evaluation runs, and handles failure exports."""

    def __init__(
        self,
        runs_dir: Optional[Path] = None,
        registry: Optional[ProviderRegistry] = None,
        scoring_config: Optional[ScoringConfig] = None,
    ) -> None:
        settings = get_settings()
        self.runs_dir = runs_dir or settings.runs_dir
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.registry = registry or ProviderRegistry()
        self.scoring_config = scoring_config or ScoringConfig(
            pass_threshold=settings.pass_threshold
        )
        self.engine = EvaluationEngine(scoring_config=self.scoring_config)

    def run_suite(
        self,
        cases: Sequence[EvaluationCase],
        provider_name: str,
        model_name: str,
        run_name: str = "Evaluation Run",
        system_prompt_override: Optional[str] = None,
        temperature: float = 0.0,
        enable_llm_judge: bool = False,
        judge_provider: Optional[str] = None,
        judge_model: Optional[str] = None,
        prompt_version_id: Optional[str] = None,
        notes: str = "",
        save_run: bool = True,
    ) -> EvaluationRun:
        """Execute a set of evaluation cases and compute reproducible aggregate metrics."""
        if not cases:
            raise ValueError("Cannot run evaluation suite with zero cases.")

        eval_results: List[EvaluationResult] = []
        for case in cases:
            effective_system = (
                system_prompt_override
                if system_prompt_override is not None and system_prompt_override.strip()
                else case.system_prompt
            )

            # Compose user prompt with reference_context when present so live LLMs see the context
            effective_user = case.user_input
            if case.reference_context.strip():
                effective_user = (
                    f"Reference Context:\n{case.reference_context}\n\n"
                    f"Question / Task:\n{case.user_input}"
                )

            demo_payload = (
                {
                    "reference_context": case.reference_context,
                    "expected_answer": case.expected_answer,
                    "expected_constraints": case.expected_constraints,
                    "evaluation_criteria": case.evaluation_criteria,
                }
                if provider_name == "offline_demo"
                else None
            )

            provider_resp = self.registry.execute(
                provider_name=provider_name,
                model_name=model_name,
                system_prompt=effective_system,
                user_prompt=effective_user,
                temperature=temperature,
                demo_case=demo_payload,
            )

            result = self.engine.evaluate_response(
                case_id=case.test_id,
                response_text=provider_resp.content,
                category=case.category,
                system_prompt=effective_system,
                user_input=case.user_input,
                reference_context=case.reference_context,
                expected_answer=case.expected_answer,
                evaluation_criteria=case.evaluation_criteria,
                expected_constraints=case.expected_constraints,
                provider_response=provider_resp,
                enable_llm_judge=enable_llm_judge,
                judge_provider=judge_provider,
                judge_model=judge_model,
            )
            eval_results.append(result)

        summary = self._compute_summary(eval_results)
        run_id = f"run_{uuid.uuid4().hex[:10]}"
        run_record = EvaluationRun(
            run_id=run_id,
            run_name=run_name.strip() or run_id,
            created_at=utc_now_iso(),
            provider_name=provider_name,
            model_name=model_name,
            is_offline_demo=(provider_name == "offline_demo"),
            pass_threshold=self.scoring_config.pass_threshold,
            scoring_weights=self.scoring_config.normalized_weights(),
            case_ids=[c.test_id for c in cases],
            summary=summary,
            results=[r.to_dict() for r in eval_results],
            prompt_version_id=prompt_version_id,
            notes=notes,
        )

        if save_run:
            self.save_run(run_record)

        logger.info(
            "Completed evaluation run %s | model=%s/%s | passed=%d/%d | avg_score=%.3f",
            run_record.run_id,
            provider_name,
            model_name,
            summary.passed_cases,
            summary.total_cases,
            summary.average_score,
        )
        return run_record

    def rerun_previous(
        self,
        previous_run_id: str,
        dataset_manager: DatasetManager,
        provider_name: Optional[str] = None,
        model_name: Optional[str] = None,
        run_name: Optional[str] = None,
        system_prompt_override: Optional[str] = None,
        enable_llm_judge: bool = False,
    ) -> EvaluationRun:
        """Re-run the exact test case IDs from a saved run for regression testing."""
        prev = self.load_run(previous_run_id)
        if prev is None:
            raise KeyError(f"Previous run '{previous_run_id}' not found.")

        cases_by_id = {c.test_id: c for c in dataset_manager.load_cases()}
        ordered_cases = [
            cases_by_id[cid] for cid in prev.case_ids if cid in cases_by_id
        ]
        if not ordered_cases:
            raise ValueError(
                f"None of the case IDs from run '{previous_run_id}' exist in the current dataset."
            )

        target_provider = provider_name or prev.provider_name
        target_model = model_name or prev.model_name
        target_name = run_name or f"Re-run of {prev.run_name}"

        return self.run_suite(
            cases=ordered_cases,
            provider_name=target_provider,
            model_name=target_model,
            run_name=target_name,
            system_prompt_override=system_prompt_override,
            enable_llm_judge=enable_llm_judge,
            prompt_version_id=prev.prompt_version_id,
            notes=f"Re-run baseline: {prev.run_id}",
        )

    def save_run(self, run: EvaluationRun) -> Path:
        """Persist an ``EvaluationRun`` to disk."""
        path = self.runs_dir / f"{run.run_id}.json"
        save_json(path, run.to_dict())
        return path

    def load_run(self, run_id: str) -> Optional[EvaluationRun]:
        """Load a saved run by ``run_id``."""
        path = self.runs_dir / f"{run_id}.json"
        payload = load_json(path, default=None)
        if payload is None:
            return None
        return EvaluationRun.from_dict(payload)

    def list_runs(self) -> List[EvaluationRun]:
        """List all saved evaluation runs ordered newest first."""
        runs: List[EvaluationRun] = []
        for path in sorted(self.runs_dir.glob("run_*.json")):
            payload = load_json(path, default=None)
            if isinstance(payload, dict):
                runs.append(EvaluationRun.from_dict(payload))
        return sorted(runs, key=lambda r: r.created_at, reverse=True)

    def delete_run(self, run_id: str) -> bool:
        """Delete a saved evaluation run file."""
        path = self.runs_dir / f"{run_id}.json"
        if path.exists():
            path.unlink()
            return True
        return False

    @staticmethod
    def get_failed_results(run: EvaluationRun) -> List[Dict[str, Any]]:
        """Return only failed case result payloads from a run."""
        return [r for r in run.results if not r.get("passed", False)]

    @staticmethod
    def failed_results_to_dataframe(run: EvaluationRun) -> pd.DataFrame:
        """Convert failed cases from a run into a flat pandas DataFrame for inspection/export."""
        failed = [r for r in run.results if not r.get("passed", False)]
        rows = []
        for item in failed:
            scores = item.get("heuristic_scores") or {}
            rows.append(
                {
                    "run_id": run.run_id,
                    "case_id": item.get("case_id"),
                    "category": item.get("category"),
                    "provider": item.get("provider_name"),
                    "model": item.get("model_name"),
                    "overall_score": item.get("overall_heuristic_score"),
                    "failed_checks": ", ".join(item.get("failed_checks") or []),
                    "failure_summary": item.get("failure_summary"),
                    "relevance": scores.get("relevance"),
                    "factual_correctness": scores.get("factual_correctness"),
                    "completeness": scores.get("completeness"),
                    "instruction_following": scores.get("instruction_following"),
                    "response_excerpt": str(item.get("response_text") or "")[:300],
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def _compute_summary(results: Sequence[EvaluationResult]) -> RunSummary:
        total = len(results)
        passed = sum(1 for r in results if r.passed)
        failed = total - passed
        pass_rate = round(passed / total, 4) if total else 0.0
        avg_score = (
            round(sum(r.overall_heuristic_score for r in results) / total, 4)
            if total
            else 0.0
        )

        measured_latencies = [
            r.latency_ms for r in results if r.latency_ms is not None
        ]
        avg_latency = (
            round(sum(measured_latencies) / len(measured_latencies), 2)
            if measured_latencies
            else None
        )

        criteria_averages: Dict[str, float] = {}
        for criterion in CRITERIA_NAMES:
            vals = [r.heuristic_scores.get(criterion, 0.0) for r in results]
            criteria_averages[criterion] = round(sum(vals) / len(vals), 4) if vals else 0.0

        return RunSummary(
            total_cases=total,
            passed_cases=passed,
            failed_cases=failed,
            pass_rate=pass_rate,
            average_score=avg_score,
            measured_latency_count=len(measured_latencies),
            average_latency_ms=avg_latency,
            criteria_averages=criteria_averages,
        )
