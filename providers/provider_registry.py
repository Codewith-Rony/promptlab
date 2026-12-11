"""Registry and factory for accessing configured LLM and offline demo providers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from config.settings import get_settings
from providers.base_provider import BaseLLMProvider, ProviderResponse
from providers.gemini_provider import GeminiProvider
from providers.offline_provider import OfflineDemoProvider
from providers.openai_provider import OpenAIProvider


@dataclass(frozen=True)
class ModelOption:
    """Selectable provider + model entry for UI and evaluation pipelines."""

    provider: str
    model: str
    label: str
    is_configured: bool
    is_offline_demo: bool


class ProviderRegistry:
    """Central registry for resolving and invoking PromptLab providers."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._providers: Dict[str, BaseLLMProvider] = {
            "openai": OpenAIProvider(),
            "gemini": GeminiProvider(),
            "offline_demo": OfflineDemoProvider(),
        }

    def get_provider(self, provider_name: str) -> BaseLLMProvider:
        """Return the provider instance for ``provider_name``."""
        key = provider_name.strip().lower()
        if key not in self._providers:
            raise ValueError(f"Unsupported provider: {provider_name}")
        return self._providers[key]

    def list_model_options(self, include_unconfigured_live: bool = True) -> List[ModelOption]:
        """Return all available live models and offline demo profiles."""
        options: List[ModelOption] = []

        openai_ok = self._providers["openai"].is_configured()
        if openai_ok or include_unconfigured_live:
            for model in self.settings.openai_models:
                status_tag = "Live" if openai_ok else "API key missing"
                options.append(
                    ModelOption(
                        provider="openai",
                        model=model,
                        label=f"OpenAI / {model} ({status_tag})",
                        is_configured=openai_ok,
                        is_offline_demo=False,
                    )
                )

        gemini_ok = self._providers["gemini"].is_configured()
        if gemini_ok or include_unconfigured_live:
            for model in self.settings.gemini_models:
                status_tag = "Live" if gemini_ok else "API key missing"
                options.append(
                    ModelOption(
                        provider="gemini",
                        model=model,
                        label=f"Gemini / {model} ({status_tag})",
                        is_configured=gemini_ok,
                        is_offline_demo=False,
                    )
                )

        for profile in self.settings.offline_demo_profiles:
            options.append(
                ModelOption(
                    provider="offline_demo",
                    model=profile,
                    label=f"Offline Demo / {profile}",
                    is_configured=True,
                    is_offline_demo=True,
                )
            )
        return options

    def get_default_selection(self) -> ModelOption:
        """Return the best available default model (live if configured, else offline demo)."""
        if self._providers["openai"].is_configured():
            model = self.settings.default_openai_model
            return ModelOption(
                provider="openai",
                model=model,
                label=f"OpenAI / {model} (Live)",
                is_configured=True,
                is_offline_demo=False,
            )
        if self._providers["gemini"].is_configured():
            model = self.settings.default_gemini_model
            return ModelOption(
                provider="gemini",
                model=model,
                label=f"Gemini / {model} (Live)",
                is_configured=True,
                is_offline_demo=False,
            )
        profile = self.settings.offline_demo_profiles[0]
        return ModelOption(
            provider="offline_demo",
            model=profile,
            label=f"Offline Demo / {profile}",
            is_configured=True,
            is_offline_demo=True,
        )

    def execute(
        self,
        provider_name: str,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> ProviderResponse:
        """Invoke the requested provider and return a normalized ``ProviderResponse``."""
        provider = self.get_provider(provider_name)
        return provider.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
