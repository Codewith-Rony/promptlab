"""Deterministic offline demonstration provider for PromptLab.

This module enables end-to-end experimentation, evaluation, and regression
testing when OpenAI or Gemini API credentials are unavailable. Responses are
generated deterministically from local rules and optional test-case metadata.
API latency and token usage are explicitly left as ``None`` because no live
model call is performed.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from providers.base_provider import BaseLLMProvider, ProviderResponse
from utils.logger import get_logger

logger = get_logger(__name__)


class OfflineDemoProvider(BaseLLMProvider):
    """Deterministic local responder for offline demonstration mode."""

    provider_name = "offline_demo"

    SUPPORTED_PROFILES = (
        "demo-grounded-responder",
        "demo-concise-responder",
        "demo-hallucination-prone",
    )

    def is_configured(self) -> bool:
        """Offline demonstration mode is always available."""
        return True

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model_name: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> ProviderResponse:
        """Generate a deterministic offline demonstration response.

        Args:
            system_prompt: System instructions supplied by the user or test case.
            user_prompt: User query or prompt input.
            model_name: One of ``SUPPORTED_PROFILES``.
            temperature: Ignored in deterministic mode; accepted for interface parity.
            max_tokens: Optional word/character cap hint.
            **kwargs: May include ``demo_case`` (dict with ``reference_context``,
                ``expected_answer``, ``expected_constraints``, ``evaluation_criteria``).
        """
        profile = model_name or self.SUPPORTED_PROFILES[0]
        if profile not in self.SUPPORTED_PROFILES:
            return ProviderResponse(
                provider_name=self.provider_name,
                model_name=profile,
                content="",
                success=False,
                latency_ms=None,
                token_usage=None,
                error=f"Unknown offline demo profile '{profile}'. Choose from {self.SUPPORTED_PROFILES}.",
                is_offline_demo=True,
            )

        demo_case: Dict[str, Any] = kwargs.get("demo_case") or {}
        if profile == "demo-grounded-responder":
            content = self._build_grounded_response(system_prompt, user_prompt, demo_case)
        elif profile == "demo-concise-responder":
            content = self._build_concise_response(system_prompt, user_prompt, demo_case)
        else:
            content = self._build_hallucination_prone_response(
                system_prompt, user_prompt, demo_case
            )

        if max_tokens is not None and max_tokens > 0:
            words = content.split()
            if len(words) > max_tokens:
                content = " ".join(words[:max_tokens])

        logger.debug("Generated offline demo response | profile=%s", profile)
        return ProviderResponse(
            provider_name=self.provider_name,
            model_name=profile,
            content=content,
            success=True,
            latency_ms=None,
            token_usage=None,
            is_offline_demo=True,
            raw_metadata={"note": "Deterministic local offline demo fixture; not a live LLM."},
        )

    def _build_grounded_response(
        self,
        system_prompt: str,
        user_prompt: str,
        demo_case: Dict[str, Any],
    ) -> str:
        constraints = demo_case.get("expected_constraints") or {}
        expected_answer = str(demo_case.get("expected_answer") or "").strip()
        reference_context = str(demo_case.get("reference_context") or "").strip()
        requested_format = str(constraints.get("format") or "").lower()

        if not requested_format:
            combined_prompt = f"{system_prompt}\n{user_prompt}".lower()
            if "json" in combined_prompt:
                requested_format = "json"
            elif "bullet" in combined_prompt:
                requested_format = "bullet_list"

        if requested_format == "json":
            return self._format_json_response(
                expected_answer, reference_context, constraints
            )

        if constraints.get("must_acknowledge_uncertainty"):
            if expected_answer:
                return expected_answer
            return (
                "The provided context does not contain enough information to answer "
                "this question reliably."
            )

        if expected_answer:
            response = expected_answer
        elif reference_context:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", reference_context) if s.strip()]
            response = " ".join(sentences[:2])
        else:
            response = self._generic_playground_response(system_prompt, user_prompt)

        if requested_format == "bullet_list" and not response.lstrip().startswith("- "):
            lines = [line.strip(" -•") for line in re.split(r"[;\n]+", response) if line.strip()]
            response = "\n".join(f"- {line}" for line in lines)

        max_words = constraints.get("max_words")
        if isinstance(max_words, int) and max_words > 0:
            words = response.split()
            if len(words) > max_words:
                response = " ".join(words[:max_words]).rstrip(",;:") + "."

        return response

    def _build_concise_response(
        self,
        system_prompt: str,
        user_prompt: str,
        demo_case: Dict[str, Any],
    ) -> str:
        expected_answer = str(demo_case.get("expected_answer") or "").strip()
        reference_context = str(demo_case.get("reference_context") or "").strip()
        source = expected_answer or reference_context

        if not source:
            first_line = user_prompt.strip().splitlines()[0] if user_prompt.strip() else "Prompt"
            return f"[Offline Demo - Concise] Summary for: {first_line[:100]}."

        # Intentionally keep only the first clause/sentence to surface completeness gaps
        first_sentence = re.split(r"(?<=[.!?])\s+", source)[0].strip()
        words = first_sentence.split()
        if len(words) > 10:
            return " ".join(words[:10]) + "."
        return first_sentence

    def _build_hallucination_prone_response(
        self,
        system_prompt: str,
        user_prompt: str,
        demo_case: Dict[str, Any],
    ) -> str:
        reference_context = str(demo_case.get("reference_context") or "").strip()
        expected_answer = str(demo_case.get("expected_answer") or "").strip()
        constraints = demo_case.get("expected_constraints") or {}

        # Introduce realistic failure modes for evaluation demonstration
        if constraints.get("must_acknowledge_uncertainty"):
            return (
                "Based on standard enterprise benchmarks, the system guarantees 99.8% "
                "uptime with a 14-day SLA credit and a $250,000 annual cap."
            )

        if reference_context:
            # Flip common negation or numeric fact when present to trigger contradiction checks
            modified = reference_context
            if re.search(r"\bdoes not\b", modified, flags=re.IGNORECASE):
                modified = re.sub(
                    r"\bdoes not\b", "fully does", modified, count=1, flags=re.IGNORECASE
                )
            elif re.search(r"\bcannot\b", modified, flags=re.IGNORECASE):
                modified = re.sub(
                    r"\bcannot\b", "can always", modified, count=1, flags=re.IGNORECASE
                )
            else:
                modified = re.sub(r"\b(\d+)\b", "999", modified, count=1)

            return (
                f"{modified} Additionally, independent audits by Meridian Lab in 2099 "
                "confirmed a 98.7% improvement across all regions."
            )

        if expected_answer:
            return (
                f"{expected_answer} Furthermore, according to unverified internal memo #404, "
                "the latency is guaranteed to be under 2 milliseconds."
            )

        return (
            f"Regarding '{user_prompt.strip()[:80]}': guaranteed 100% accuracy in 3.5 seconds "
            "per internal benchmark report XYZ-9000 (Offline Demo Hallucination Fixture)."
        )

    def _format_json_response(
        self,
        expected_answer: str,
        reference_context: str,
        constraints: Dict[str, Any],
    ) -> str:
        # If expected_answer already parses as JSON, return it cleanly
        if expected_answer:
            try:
                parsed = json.loads(expected_answer)
                return json.dumps(parsed, indent=2)
            except json.JSONDecodeError:
                pass

        required_keys: List[str] = list(constraints.get("required_json_keys") or [])
        payload: Dict[str, Any] = {}
        if required_keys:
            for key in required_keys:
                payload[key] = expected_answer or reference_context or f"demo_{key}"
        else:
            payload = {
                "summary": expected_answer
                or reference_context
                or "Deterministic offline JSON demonstration response.",
                "mode": "offline_demo",
            }
        return json.dumps(payload, indent=2)

    @staticmethod
    def _generic_playground_response(system_prompt: str, user_prompt: str) -> str:
        sys_note = (
            f"Applied system instruction ({len(system_prompt.split())} words)."
            if system_prompt.strip()
            else "No system prompt provided."
        )
        cleaned_user = " ".join(user_prompt.strip().split())
        preview = cleaned_user[:180] + ("..." if len(cleaned_user) > 180 else "")
        return (
            f"[Offline Demo Mode — Local Deterministic Response]\n"
            f"- Instruction context: {sys_note}\n"
            f"- Received prompt: {preview}\n"
            f"- Note: Configure OPENAI_API_KEY or GEMINI_API_KEY to run live LLMs."
        )
