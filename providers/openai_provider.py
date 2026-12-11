"""OpenAI API provider integration for PromptLab."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from config.settings import get_settings
from providers.base_provider import BaseLLMProvider, ProviderResponse, TokenUsage
from utils.logger import get_logger

logger = get_logger(__name__)


class OpenAIProvider(BaseLLMProvider):
    """Live OpenAI Chat Completions provider using the official OpenAI SDK."""

    provider_name = "openai"

    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        self.api_key = (
            api_key if api_key is not None else settings.openai_api_key
        ).strip()
        self.default_model = default_model or settings.default_openai_model
        self.timeout_seconds = timeout_seconds or settings.request_timeout_seconds

    def is_configured(self) -> bool:
        """Return True when an OpenAI API key is present."""
        return bool(self.api_key)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model_name: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> ProviderResponse:
        """Send a prompt to the OpenAI Chat Completions API and measure latency."""
        target_model = model_name or self.default_model

        if not self.is_configured():
            return ProviderResponse(
                provider_name=self.provider_name,
                model_name=target_model,
                content="",
                success=False,
                latency_ms=None,
                token_usage=None,
                error="OPENAI_API_KEY is not configured. Add it to .env or environment variables.",
                is_offline_demo=False,
            )

        try:
            import openai
        except ImportError as exc:
            logger.error("openai package is not installed: %s", exc)
            return ProviderResponse(
                provider_name=self.provider_name,
                model_name=target_model,
                content="",
                success=False,
                error="The 'openai' Python package is not installed.",
                is_offline_demo=False,
            )

        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        request_params: Dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            request_params["max_tokens"] = max_tokens

        client = openai.OpenAI(api_key=self.api_key, timeout=self.timeout_seconds)

        started_at = time.perf_counter()
        try:
            completion = client.chat.completions.create(**request_params)
            elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)

            content = ""
            if completion.choices and completion.choices[0].message:
                content = completion.choices[0].message.content or ""

            usage_obj = getattr(completion, "usage", None)
            token_usage = None
            if usage_obj is not None:
                token_usage = TokenUsage(
                    prompt_tokens=getattr(usage_obj, "prompt_tokens", None),
                    completion_tokens=getattr(usage_obj, "completion_tokens", None),
                    total_tokens=getattr(usage_obj, "total_tokens", None),
                )

            logger.info(
                "OpenAI response received | model=%s | latency_ms=%.2f",
                target_model,
                elapsed_ms,
            )
            return ProviderResponse(
                provider_name=self.provider_name,
                model_name=target_model,
                content=content,
                success=True,
                latency_ms=elapsed_ms,
                token_usage=token_usage,
                is_offline_demo=False,
                raw_metadata={"finish_reason": completion.choices[0].finish_reason}
                if completion.choices
                else None,
            )

        except openai.AuthenticationError as exc:
            elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            logger.warning("OpenAI authentication failed: %s", exc)
            return ProviderResponse(
                provider_name=self.provider_name,
                model_name=target_model,
                content="",
                success=False,
                latency_ms=elapsed_ms,
                error=f"OpenAI authentication error: {exc}",
                is_offline_demo=False,
            )
        except openai.RateLimitError as exc:
            elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            logger.warning("OpenAI rate limit exceeded: %s", exc)
            return ProviderResponse(
                provider_name=self.provider_name,
                model_name=target_model,
                content="",
                success=False,
                latency_ms=elapsed_ms,
                error=f"OpenAI rate limit error: {exc}",
                is_offline_demo=False,
            )
        except (openai.APIConnectionError, openai.APITimeoutError) as exc:
            elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            logger.warning("OpenAI network/timeout error: %s", exc)
            return ProviderResponse(
                provider_name=self.provider_name,
                model_name=target_model,
                content="",
                success=False,
                latency_ms=elapsed_ms,
                error=f"OpenAI connection/timeout error: {exc}",
                is_offline_demo=False,
            )
        except openai.APIError as exc:
            elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            logger.error("OpenAI API error: %s", exc)
            return ProviderResponse(
                provider_name=self.provider_name,
                model_name=target_model,
                content="",
                success=False,
                latency_ms=elapsed_ms,
                error=f"OpenAI API error: {exc}",
                is_offline_demo=False,
            )
        except Exception as exc:  # pragma: no cover - defensive fallback
            elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
            logger.exception("Unexpected OpenAI error")
            return ProviderResponse(
                provider_name=self.provider_name,
                model_name=target_model,
                content="",
                success=False,
                latency_ms=elapsed_ms,
                error=f"Unexpected OpenAI error: {exc}",
                is_offline_demo=False,
            )
