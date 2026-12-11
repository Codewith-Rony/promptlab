"""Optional LLM-as-a-judge evaluation module for subjective quality assessment."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

from evaluation.scoring import CRITERIA_NAMES
from providers.provider_registry import ProviderRegistry
from utils.logger import get_logger

logger = get_logger(__name__)

JUDGE_SYSTEM_PROMPT = """You are an impartial AI evaluation judge.
Score the candidate response strictly on the 6 criteria from 0.0 to 1.0:
- relevance
- factual_correctness
- completeness
- instruction_following
- consistency
- response_clarity

Return ONLY valid JSON with keys:
{
  "scores": {
    "relevance": 0.0,
    "factual_correctness": 0.0,
    "completeness": 0.0,
    "instruction_following": 0.0,
    "consistency": 0.0,
    "response_clarity": 0.0
  },
  "overall_score": 0.0,
  "rationale": "concise explanation",
  "detected_issues": ["list of any issues"]
}"""


@dataclass
class JudgeResult:
    """Result from optional LLM-as-a-judge evaluation."""

    executed: bool
    status: str  # "completed", "unavailable", "error", "disabled"
    score_source: str = "llm_judge"
    judge_provider: Optional[str] = None
    judge_model: Optional[str] = None
    scores: Dict[str, float] = field(default_factory=dict)
    overall_score: Optional[float] = None
    rationale: str = ""
    detected_issues: list[str] = field(default_factory=list)
    latency_ms: Optional[float] = None
    token_usage: Optional[Dict[str, Optional[int]]] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize judge output to dictionary."""
        return asdict(self)


class LLMJudge:
    """Executes subjective LLM-as-a-judge scoring only when a live provider is configured."""

    def __init__(self, registry: Optional[ProviderRegistry] = None) -> None:
        self.registry = registry or ProviderRegistry()

    def evaluate(
        self,
        provider_name: str,
        model_name: str,
        user_input: str,
        candidate_response: str,
        system_prompt: str = "",
        reference_context: str = "",
        expected_answer: str = "",
        expected_constraints: Optional[Dict[str, Any]] = None,
    ) -> JudgeResult:
        """Run an LLM-as-a-judge evaluation if live credentials exist."""
        if provider_name == "offline_demo":
            return JudgeResult(
                executed=False,
                status="unavailable",
                judge_provider=provider_name,
                judge_model=model_name,
                error="LLM-as-a-judge requires a live OpenAI or Gemini API key and is not simulated in offline mode.",
            )

        provider = self.registry.get_provider(provider_name)
        if not provider.is_configured():
            return JudgeResult(
                executed=False,
                status="unavailable",
                judge_provider=provider_name,
                judge_model=model_name,
                error=f"Provider '{provider_name}' is not configured with an API key.",
            )

        judge_prompt = (
            f"System Prompt Given to Candidate:\n{system_prompt or '(none)'}\n\n"
            f"User Input:\n{user_input}\n\n"
            f"Reference Context:\n{reference_context or '(none)'}\n\n"
            f"Expected Answer / Criteria:\n{expected_answer or '(none)'}\n\n"
            f"Expected Constraints:\n{json.dumps(expected_constraints or {}, indent=2)}\n\n"
            f"Candidate Response:\n{candidate_response}"
        )

        resp = provider.generate(
            system_prompt=JUDGE_SYSTEM_PROMPT,
            user_prompt=judge_prompt,
            model_name=model_name,
            temperature=0.0,
        )

        if not resp.success:
            return JudgeResult(
                executed=False,
                status="error",
                judge_provider=provider_name,
                judge_model=model_name,
                latency_ms=resp.latency_ms,
                error=resp.error or "LLM judge invocation failed.",
            )

        parsed = self._parse_judge_json(resp.content)
        if parsed is None:
            logger.warning("LLM judge returned unparseable JSON")
            return JudgeResult(
                executed=False,
                status="error",
                judge_provider=provider_name,
                judge_model=model_name,
                latency_ms=resp.latency_ms,
                token_usage=resp.token_usage.to_dict() if resp.token_usage else None,
                error="Judge response could not be parsed as valid JSON.",
            )

        raw_scores = parsed.get("scores") or {}
        clean_scores: Dict[str, float] = {}
        for criterion in CRITERIA_NAMES:
            val = raw_scores.get(criterion)
            if isinstance(val, (int, float)):
                clean_scores[criterion] = round(max(0.0, min(1.0, float(val))), 4)

        overall = parsed.get("overall_score")
        if isinstance(overall, (int, float)):
            overall_val = round(max(0.0, min(1.0, float(overall))), 4)
        elif clean_scores:
            overall_val = round(sum(clean_scores.values()) / len(clean_scores), 4)
        else:
            overall_val = None

        return JudgeResult(
            executed=True,
            status="completed",
            judge_provider=provider_name,
            judge_model=model_name,
            scores=clean_scores,
            overall_score=overall_val,
            rationale=str(parsed.get("rationale") or ""),
            detected_issues=[str(x) for x in (parsed.get("detected_issues") or [])],
            latency_ms=resp.latency_ms,
            token_usage=resp.token_usage.to_dict() if resp.token_usage else None,
        )

    @staticmethod
    def _parse_judge_json(raw_text: str) -> Optional[Dict[str, Any]]:
        cleaned = raw_text.strip()
        try:
            data = json.loads(cleaned)
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if not match:
                return None
            try:
                data = json.loads(match.group(0))
                return data if isinstance(data, dict) else None
            except json.JSONDecodeError:
                return None
