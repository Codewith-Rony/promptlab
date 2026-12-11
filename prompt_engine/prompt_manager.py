"""Prompt validation, template rendering, and execution orchestration."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from providers.base_provider import ProviderResponse
from providers.provider_registry import ProviderRegistry
from utils.logger import get_logger

logger = get_logger(__name__)

PLACEHOLDER_PATTERN = re.compile(r"\{\{\s*([a-zA-Z0-9_.-]+)\s*\}\}")


@dataclass
class PromptValidationResult:
    """Validation outcome for a system and user prompt pair."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    placeholders: List[str] = field(default_factory=list)


class PromptManager:
    """Handles prompt template rendering, validation, and LLM execution."""

    def __init__(self, registry: Optional[ProviderRegistry] = None) -> None:
        self.registry = registry or ProviderRegistry()

    @staticmethod
    def extract_placeholders(*texts: str) -> List[str]:
        """Extract unique ``{{variable}}`` placeholder names in order of appearance."""
        seen: List[str] = []
        for text in texts:
            for match in PLACEHOLDER_PATTERN.findall(text or ""):
                if match not in seen:
                    seen.append(match)
        return seen

    @staticmethod
    def render_template(text: str, variables: Optional[Dict[str, Any]] = None) -> str:
        """Substitute ``{{variable}}`` placeholders with provided values."""
        if not text or not variables:
            return text

        def _replace(match: re.Match[str]) -> str:
            key = match.group(1)
            if key in variables and variables[key] is not None:
                return str(variables[key])
            return match.group(0)

        return PLACEHOLDER_PATTERN.sub(_replace, text)

    def validate_prompts(
        self,
        system_prompt: str,
        user_prompt: str,
        variables: Optional[Dict[str, Any]] = None,
    ) -> PromptValidationResult:
        """Validate prompt inputs and check for unresolved template variables."""
        errors: List[str] = []
        warnings: List[str] = []

        if not (user_prompt or "").strip():
            errors.append("User prompt cannot be empty.")

        rendered_sys = self.render_template(system_prompt, variables)
        rendered_user = self.render_template(user_prompt, variables)
        unresolved = self.extract_placeholders(rendered_sys, rendered_user)

        if unresolved:
            warnings.append(
                f"Unresolved template placeholders: {', '.join(unresolved)}"
            )

        if not (system_prompt or "").strip():
            warnings.append("System prompt is empty; behavior relies solely on user prompt.")

        return PromptValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            placeholders=unresolved,
        )

    def run_prompt(
        self,
        provider_name: str,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        variables: Optional[Dict[str, Any]] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> ProviderResponse:
        """Validate, render, and execute a prompt against a single provider/model."""
        rendered_sys = self.render_template(system_prompt, variables)
        rendered_user = self.render_template(user_prompt, variables)

        validation = self.validate_prompts(rendered_sys, rendered_user)
        if not validation.is_valid:
            return ProviderResponse(
                provider_name=provider_name,
                model_name=model_name,
                content="",
                success=False,
                error="; ".join(validation.errors),
                is_offline_demo=(provider_name == "offline_demo"),
            )

        logger.info(
            "Executing prompt | provider=%s | model=%s", provider_name, model_name
        )
        return self.registry.execute(
            provider_name=provider_name,
            model_name=model_name,
            system_prompt=rendered_sys,
            user_prompt=rendered_user,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )

    def compare_models(
        self,
        targets: List[Tuple[str, str]],
        system_prompt: str,
        user_prompt: str,
        variables: Optional[Dict[str, Any]] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> List[ProviderResponse]:
        """Run the same prompt across multiple ``(provider, model)`` pairs."""
        results: List[ProviderResponse] = []
        for provider_name, model_name in targets:
            response = self.run_prompt(
                provider_name=provider_name,
                model_name=model_name,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                variables=variables,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
            results.append(response)
        return results
