"""Unified evaluation engine combining deterministic heuristics, failure checks, and optional LLM judge."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from config.settings import get_settings
from evaluation.hallucination_checks import (
    HEURISTIC_LIMITATION_NOTE,
    FailureFinding,
    run_all_hallucination_checks,
)
from evaluation.judge import JudgeResult, LLMJudge
from evaluation.scoring import (
    HeuristicScoreBreakdown,
    ScoringConfig,
    compute_heuristic_scores,
)
from providers.base_provider import ProviderResponse
from utils.data_loader import utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class EvaluationResult:
    """Complete evaluation outcome for one candidate response."""

    case_id: str
    category: str
    provider_name: str
    model_name: str
    is_offline_demo: bool
    response_text: str
    execution_success: bool
    passed: bool
    overall_heuristic_score: float
    heuristic_scores: Dict[str, float]
    heuristic_notes: Dict[str, str]
    failure_findings: List[FailureFinding]
    failed_checks: List[str]
    failure_summary: str
    llm_judge: Optional[JudgeResult] = None
    latency_ms: Optional[float] = None
    token_usage: Optional[Dict[str, Optional[int]]] = None
    execution_error: Optional[str] = None
    limitation_note: str = HEURISTIC_LIMITATION_NOTE
    evaluated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        """Convert evaluation result into a JSON-serializable dictionary."""
        return {
            "case_id": self.case_id,
            "category": self.category,
            "provider_name": self.provider_name,
            "model_name": self.model_name,
            "is_offline_demo": self.is_offline_demo,
            "response_text": self.response_text,
            "execution_success": self.execution_success,
            "passed": self.passed,
            "overall_heuristic_score": self.overall_heuristic_score,
            "heuristic_scores": dict(self.heuristic_scores),
            "heuristic_notes": dict(self.heuristic_notes),
            "failure_findings": [f.to_dict() for f in self.failure_findings],
            "failed_checks": list(self.failed_checks),
            "failure_summary": self.failure_summary,
            "llm_judge": self.llm_judge.to_dict() if self.llm_judge else None,
            "latency_ms": self.latency_ms,
            "token_usage": self.token_usage,
            "execution_error": self.execution_error,
            "limitation_note": self.limitation_note,
            "evaluated_at": self.evaluated_at,
        }


class EvaluationEngine:
    """Orchestrates deterministic evaluation checks, scoring, and optional LLM judging."""

    def __init__(
        self,
        scoring_config: Optional[ScoringConfig] = None,
        judge: Optional[LLMJudge] = None,
    ) -> None:
        settings = get_settings()
        self.scoring_config = scoring_config or ScoringConfig(
            pass_threshold=settings.pass_threshold
        )
        self.judge = judge or LLMJudge()

    def evaluate_response(
        self,
        case_id: str,
        response_text: str,
        category: str = "general",
        system_prompt: str = "",
        user_input: str = "",
        reference_context: str = "",
        expected_answer: str = "",
        evaluation_criteria: Optional[Sequence[str]] = None,
        expected_constraints: Optional[Dict[str, Any]] = None,
        peer_responses: Optional[Sequence[str]] = None,
        provider_response: Optional[ProviderResponse] = None,
        enable_llm_judge: bool = False,
        judge_provider: Optional[str] = None,
        judge_model: Optional[str] = None,
    ) -> EvaluationResult:
        """Evaluate a candidate response deterministically and optionally via LLM judge."""
        provider_name = (
            provider_response.provider_name if provider_response else "manual"
        )
        model_name = provider_response.model_name if provider_response else "manual"
        is_offline = (
            provider_response.is_offline_demo if provider_response else False
        )
        latency_ms = provider_response.latency_ms if provider_response else None
        token_usage = (
            provider_response.token_usage.to_dict()
            if provider_response and provider_response.token_usage
            else None
        )

        if provider_response and not provider_response.success:
            zero_scores = {
                "relevance": 0.0,
                "factual_correctness": 0.0,
                "completeness": 0.0,
                "instruction_following": 0.0,
                "consistency": 0.0,
                "response_clarity": 0.0,
            }
            return EvaluationResult(
                case_id=case_id,
                category=category,
                provider_name=provider_name,
                model_name=model_name,
                is_offline_demo=is_offline,
                response_text="",
                execution_success=False,
                passed=False,
                overall_heuristic_score=0.0,
                heuristic_scores=zero_scores,
                heuristic_notes={k: "Provider execution failed." for k in zero_scores},
                failure_findings=[],
                failed_checks=["provider_execution_error"],
                failure_summary=provider_response.error or "Provider call failed.",
                latency_ms=latency_ms,
                token_usage=token_usage,
                execution_error=provider_response.error,
            )

        findings = run_all_hallucination_checks(
            response_text=response_text,
            system_prompt=system_prompt,
            user_input=user_input,
            reference_context=reference_context,
            expected_answer=expected_answer,
            evaluation_criteria=evaluation_criteria,
            expected_constraints=expected_constraints,
            peer_responses=peer_responses,
        )

        breakdown: HeuristicScoreBreakdown = compute_heuristic_scores(
            response_text=response_text,
            findings=findings,
            user_input=user_input,
            reference_context=reference_context,
            expected_answer=expected_answer,
            evaluation_criteria=evaluation_criteria,
            expected_constraints=expected_constraints,
            config=self.scoring_config,
        )

        failed_findings = [f for f in findings if not f.passed]
        failed_checks = [f.check_name for f in failed_findings]
        has_critical = any(f.severity == "critical" for f in failed_findings)

        passed = breakdown.overall_score >= self.scoring_config.pass_threshold
        if self.scoring_config.fail_on_critical_finding and has_critical:
            passed = False

        if failed_findings:
            summary_parts = [
                f"{f.check_name}: {f.explanation}" for f in failed_findings
            ]
            failure_summary = " | ".join(summary_parts)
        else:
            failure_summary = "All deterministic checks passed."

        judge_result: Optional[JudgeResult] = None
        if enable_llm_judge:
            target_judge_provider = judge_provider or provider_name
            target_judge_model = judge_model or model_name
            judge_result = self.judge.evaluate(
                provider_name=target_judge_provider,
                model_name=target_judge_model,
                user_input=user_input,
                candidate_response=response_text,
                system_prompt=system_prompt,
                reference_context=reference_context,
                expected_answer=expected_answer,
                expected_constraints=expected_constraints,
            )

        logger.debug(
            "Evaluated case=%s | score=%.3f | passed=%s | failed_checks=%s",
            case_id,
            breakdown.overall_score,
            passed,
            failed_checks,
        )

        return EvaluationResult(
            case_id=case_id,
            category=category,
            provider_name=provider_name,
            model_name=model_name,
            is_offline_demo=is_offline,
            response_text=response_text,
            execution_success=True,
            passed=passed,
            overall_heuristic_score=breakdown.overall_score,
            heuristic_scores=breakdown.scores,
            heuristic_notes=breakdown.notes,
            failure_findings=findings,
            failed_checks=failed_checks,
            failure_summary=failure_summary,
            llm_judge=judge_result,
            latency_ms=latency_ms,
            token_usage=token_usage,
        )
