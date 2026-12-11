"""Centralized configuration management for PromptLab."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
for _env_path in (BASE_DIR / ".env", BASE_DIR.parent / ".env"):
    if _env_path.exists():
        load_dotenv(_env_path, override=False)


@dataclass
class Settings:
    """Application settings loaded from environment variables and defaults."""

    base_dir: Path = field(default_factory=lambda: BASE_DIR)
    data_dir: Path = field(default_factory=lambda: BASE_DIR / "data")
    runs_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "runs")
    reports_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "reports")
    logs_dir: Path = field(default_factory=lambda: BASE_DIR / "logs")
    datasets_dir: Path = field(default_factory=lambda: BASE_DIR / "datasets")
    sample_cases_path: Path = field(
        default_factory=lambda: BASE_DIR / "datasets" / "sample_cases.json"
    )
    prompt_versions_path: Path = field(
        default_factory=lambda: BASE_DIR / "data" / "prompt_versions.json"
    )
    comparisons_path: Path = field(
        default_factory=lambda: BASE_DIR / "data" / "model_comparisons.json"
    )

    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip()
    )
    gemini_api_key: str = field(
        default_factory=lambda: (
            os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
        ).strip()
    )

    default_openai_model: str = field(
        default_factory=lambda: os.getenv(
            "PROMPTLAB_DEFAULT_OPENAI_MODEL", "gpt-4o-mini"
        ).strip()
    )
    default_gemini_model: str = field(
        default_factory=lambda: os.getenv(
            "PROMPTLAB_DEFAULT_GEMINI_MODEL", "gemini-4-hydrogen"
        ).strip()
    )

    log_level: str = field(
        default_factory=lambda: os.getenv("PROMPTLAB_LOG_LEVEL", "INFO").upper()
    )
    pass_threshold: float = field(
        default_factory=lambda: float(os.getenv("PROMPTLAB_PASS_THRESHOLD", "0.70"))
    )
    request_timeout_seconds: int = field(
        default_factory=lambda: int(os.getenv("PROMPTLAB_REQUEST_TIMEOUT", "60"))
    )

    openai_models: List[str] = field(
        default_factory=lambda: ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"]
    )
    gemini_models: List[str] = field(
        default_factory=lambda: [
            "gemini-4-hydrogen",
            "gemini-4-neon",
            "gemini-4-carbon",
            "gemini-3.8-flash",
            "gemini-3.5-flash-lite",
            "gemini-3-flash-preview",
            "gemini-3.1-flash-lite-preview",
        ]
    )
    offline_demo_profiles: List[str] = field(
        default_factory=lambda: [
            "demo-grounded-responder",
            "demo-concise-responder",
            "demo-hallucination-prone",
        ]
    )

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.runs_dir,
            self.reports_dir,
            self.logs_dir,
            self.datasets_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def has_openai_key(self) -> bool:
        """Return True if an OpenAI API key is configured."""
        return bool(self.openai_api_key)

    def has_gemini_key(self) -> bool:
        """Return True if a Gemini API key is configured."""
        return bool(self.gemini_api_key)

    def is_offline_only(self) -> bool:
        """Return True when neither OpenAI nor Gemini API keys are available."""
        return not (self.has_openai_key() or self.has_gemini_key())

    def get_provider_status(self) -> Dict[str, bool]:
        """Return availability flags for each provider."""
        return {
            "openai": self.has_openai_key(),
            "gemini": self.has_gemini_key(),
            "offline_demo": True,
        }


def get_settings() -> Settings:
    """Create a Settings instance and ensure required directories exist."""
    settings = Settings()
    settings.ensure_directories()
    return settings
