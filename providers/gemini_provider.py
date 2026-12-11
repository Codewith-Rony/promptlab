"""Google Gemini API provider integration for PromptLab."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from config.settings import get_settings
from providers.base_provider import BaseLLMProvider, ProviderResponse, TokenUsage
from utils.logger import get_logger

logger = get_logger(__name__)

TRANSIENT_HTTP_CODES = {500, 502, 503, 504}
NON_RETRYABLE_HTTP_CODES = {400, 401, 403, 404, 429}
TRANSIENT_MESSAGE_MARKERS = (
    "504",
    "deadline exceeded",
    "deadline expired",
    "503",
    "service unavailable",
    "502",
    "bad gateway",
    "500",
    "internal server error",
    "timed out",
    "timeout",
)
NON_RETRYABLE_MESSAGE_MARKERS = (
    "api_key_invalid",
    "api key not valid",
    "permission_denied",
    "permission denied",
    "unauthenticated",
    "invalid_argument",
    "invalid argument",
    "not_found",
    "is not found",
    "no longer available",
    "quota",
    "resource_exhausted",
)


def _is_retryable_gemini_error(exc: Exception) -> bool:
    """Return True only for transient timeout or 5xx server errors.

    Authentication errors, invalid requests, missing models, and quota errors
    are never retried.
    """
    if isinstance(exc, (ValueError, TypeError)):
        return False

    try:
        from google.api_core import exceptions as google_exceptions

        non_retryable_types = tuple(
            cls
            for cls in (
                getattr(google_exceptions, "Unauthenticated", None),
                getattr(google_exceptions, "Unauthorized", None),
                getattr(google_exceptions, "PermissionDenied", None),
                getattr(google_exceptions, "InvalidArgument", None),
                getattr(google_exceptions, "NotFound", None),
                getattr(google_exceptions, "ResourceExhausted", None),
            )
            if cls is not None
        )
        if non_retryable_types and isinstance(exc, non_retryable_types):
            return False

        transient_types = tuple(
            cls
            for cls in (
                getattr(google_exceptions, "DeadlineExceeded", None),
                getattr(google_exceptions, "GatewayTimeout", None),
                getattr(google_exceptions, "ServiceUnavailable", None),
                getattr(google_exceptions, "InternalServerError", None),
                getattr(google_exceptions, "BadGateway", None),
            )
            if cls is not None
        )
        if transient_types and isinstance(exc, transient_types):
            return True
    except ImportError:
        pass

    if isinstance(exc, TimeoutError):
        return True

    status_code = getattr(exc, "code", None)
    if isinstance(status_code, int):
        if status_code in NON_RETRYABLE_HTTP_CODES:
            return False
        if status_code in TRANSIENT_HTTP_CODES:
            return True

    msg_lower = str(exc).lower()
    if any(marker in msg_lower for marker in NON_RETRYABLE_MESSAGE_MARKERS):
        return False
    return any(marker in msg_lower for marker in TRANSIENT_MESSAGE_MARKERS)


class GeminiProvider(BaseLLMProvider):
    """Live Google Gemini provider using the ``google-generativeai`` SDK."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: Optional[str] = None,
        default_model: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        max_retries: int = 2,
        backoff_seconds: float = 1.0,
    ) -> None:
        settings = get_settings()
        self.api_key = (
            api_key if api_key is not None else settings.gemini_api_key
        ).strip()
        self.default_model = default_model or settings.default_gemini_model
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else settings.request_timeout_seconds
        )
        self.max_retries = max(0, min(2, int(max_retries)))
        self.backoff_seconds = max(0.0, float(backoff_seconds))

    def is_configured(self) -> bool:
        """Return True when a Gemini API key is present."""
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
        """Send a prompt to Google Gemini with bounded retries on transient errors."""
        target_model = model_name or self.default_model

        if not self.is_configured():
            return ProviderResponse(
                provider_name=self.provider_name,
                model_name=target_model,
                content="",
                success=False,
                latency_ms=None,
                token_usage=None,
                error="GEMINI_API_KEY is not configured. Add it to .env or environment variables.",
                is_offline_demo=False,
            )

        try:
            import google.generativeai as genai
        except ImportError as exc:
            logger.error("google-generativeai package is not installed: %s", exc)
            return ProviderResponse(
                provider_name=self.provider_name,
                model_name=target_model,
                content="",
                success=False,
                error="The 'google-generativeai' Python package is not installed.",
                is_offline_demo=False,
            )

        total_attempts = 1 + self.max_retries
        started_at = time.perf_counter()

        for attempt in range(total_attempts):
            try:
                genai.configure(api_key=self.api_key)
                generation_config: Dict[str, Any] = {"temperature": temperature}
                if max_tokens is not None:
                    generation_config["max_output_tokens"] = max_tokens

                model_kwargs: Dict[str, Any] = {"generation_config": generation_config}
                if system_prompt.strip():
                    model_kwargs["system_instruction"] = system_prompt

                model = genai.GenerativeModel(model_name=target_model, **model_kwargs)
                response = model.generate_content(
                    user_prompt,
                    request_options={"timeout": self.timeout_seconds},
                )
                elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)

                content = ""
                try:
                    content = response.text or ""
                except ValueError:
                    # Fallback if candidates exist without direct .text helper
                    candidates = getattr(response, "candidates", None) or []
                    parts = []
                    for candidate in candidates:
                        cand_content = getattr(candidate, "content", None)
                        for part in getattr(cand_content, "parts", []) or []:
                            text = getattr(part, "text", None)
                            if text:
                                parts.append(text)
                    content = "\n".join(parts)

                usage_meta = getattr(response, "usage_metadata", None)
                token_usage = None
                if usage_meta is not None:
                    token_usage = TokenUsage(
                        prompt_tokens=getattr(usage_meta, "prompt_token_count", None),
                        completion_tokens=getattr(
                            usage_meta, "candidates_token_count", None
                        ),
                        total_tokens=getattr(usage_meta, "total_token_count", None),
                    )

                logger.info(
                    "Gemini response received | model=%s | attempt=%d/%d | latency_ms=%.2f",
                    target_model,
                    attempt + 1,
                    total_attempts,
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
                )

            except Exception as exc:
                retryable = _is_retryable_gemini_error(exc)
                has_more_attempts = attempt < self.max_retries

                if retryable and has_more_attempts:
                    delay = self.backoff_seconds * (2 ** attempt)
                    logger.warning(
                        "Gemini transient error | model=%s | attempt=%d/%d | retrying in %.2fs | error=%s",
                        target_model,
                        attempt + 1,
                        total_attempts,
                        delay,
                        exc,
                    )
                    if delay > 0:
                        time.sleep(delay)
                    continue

                elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
                if retryable:
                    logger.error(
                        "Gemini request timed out or failed after %d/%d attempts | model=%s | timeout=%ss | error=%s",
                        attempt + 1,
                        total_attempts,
                        target_model,
                        self.timeout_seconds,
                        exc,
                    )
                    error_msg = (
                        f"Gemini API error after {attempt + 1} attempt(s) "
                        f"(timeout={self.timeout_seconds}s): {exc}"
                    )
                else:
                    logger.error(
                        "Gemini non-retryable API error | model=%s | attempt=%d/%d | error=%s",
                        target_model,
                        attempt + 1,
                        total_attempts,
                        exc,
                    )
                    error_msg = f"Gemini API error: {exc}"

                return ProviderResponse(
                    provider_name=self.provider_name,
                    model_name=target_model,
                    content="",
                    success=False,
                    latency_ms=elapsed_ms,
                    token_usage=None,
                    error=error_msg,
                    is_offline_demo=False,
                )

        # Defensive unreachable fallback
        return ProviderResponse(  # pragma: no cover
            provider_name=self.provider_name,
            model_name=target_model,
            content="",
            success=False,
            error="Gemini request failed unexpectedly.",
            is_offline_demo=False,
        )
