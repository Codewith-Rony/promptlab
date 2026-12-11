"""LLM provider abstractions and response schema for PromptLab."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass
class TokenUsage:
    """Actual token usage reported by an LLM provider API."""

    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None

    def to_dict(self) -> Dict[str, Optional[int]]:
        """Serialize token usage fields to a dictionary."""
        return asdict(self)


@dataclass
class ProviderResponse:
    """Normalized response returned by any PromptLab provider."""

    provider_name: str
    model_name: str
    content: str
    success: bool
    latency_ms: Optional[float] = None
    token_usage: Optional[TokenUsage] = None
    error: Optional[str] = None
    is_offline_demo: bool = False
    raw_metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert response to a JSON-serializable dictionary."""
        payload = asdict(self)
        payload["token_usage"] = (
            self.token_usage.to_dict() if self.token_usage is not None else None
        )
        return payload


class BaseLLMProvider(ABC):
    """Abstract base class for live LLM providers and offline demo responders."""

    provider_name: str = "base"

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when the provider has required credentials or can execute."""

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model_name: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> ProviderResponse:
        """Execute a prompt and return a normalized ``ProviderResponse``."""
