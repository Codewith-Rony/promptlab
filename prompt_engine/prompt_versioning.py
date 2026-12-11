"""Prompt versioning, persistence, and diff comparison for PromptLab."""

from __future__ import annotations

import difflib
import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import get_settings
from utils.data_loader import load_json, save_json, utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class PromptVersion:
    """Immutable snapshot of a prompt configuration at a specific version."""

    version_id: str
    prompt_name: str
    version_number: int
    system_prompt: str
    user_prompt: str
    notes: str = ""
    tags: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)
    content_hash: str = ""

    def __post_init__(self) -> None:
        if not self.content_hash:
            digest = hashlib.sha256(
                f"{self.system_prompt}\n---\n{self.user_prompt}".encode("utf-8")
            ).hexdigest()
            self.content_hash = digest[:12]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize prompt version to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "PromptVersion":
        """Reconstruct a ``PromptVersion`` from stored JSON data."""
        return cls(
            version_id=str(payload["version_id"]),
            prompt_name=str(payload["prompt_name"]),
            version_number=int(payload["version_number"]),
            system_prompt=str(payload.get("system_prompt", "")),
            user_prompt=str(payload.get("user_prompt", "")),
            notes=str(payload.get("notes", "")),
            tags=list(payload.get("tags") or []),
            created_at=str(payload.get("created_at") or utc_now_iso()),
            content_hash=str(payload.get("content_hash", "")),
        )


@dataclass
class PromptDiffResult:
    """Comparison summary between two prompt versions."""

    version_a: PromptVersion
    version_b: PromptVersion
    system_diff: str
    user_diff: str
    system_word_delta: int
    user_word_delta: int
    system_char_delta: int
    user_char_delta: int
    identical: bool


class PromptVersionManager:
    """Persists and compares prompt versions in a JSON store."""

    def __init__(self, storage_path: Optional[Path] = None) -> None:
        settings = get_settings()
        self.storage_path = storage_path or settings.prompt_versions_path
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)

    def _load_all_raw(self) -> List[Dict[str, Any]]:
        data = load_json(self.storage_path, default=[])
        if not isinstance(data, list):
            raise ValueError(f"Expected list in {self.storage_path}")
        return data

    def list_versions(self, prompt_name: Optional[str] = None) -> List[PromptVersion]:
        """Return saved prompt versions, optionally filtered by ``prompt_name``."""
        versions = [PromptVersion.from_dict(item) for item in self._load_all_raw()]
        if prompt_name:
            versions = [v for v in versions if v.prompt_name == prompt_name]
        return sorted(versions, key=lambda v: (v.prompt_name, v.version_number))

    def list_prompt_names(self) -> List[str]:
        """Return sorted unique prompt names stored in the version repository."""
        return sorted({v.prompt_name for v in self.list_versions()})

    def get_version(self, version_id: str) -> Optional[PromptVersion]:
        """Look up a single prompt version by ``version_id``."""
        for version in self.list_versions():
            if version.version_id == version_id:
                return version
        return None

    def save_version(
        self,
        prompt_name: str,
        system_prompt: str,
        user_prompt: str,
        notes: str = "",
        tags: Optional[List[str]] = None,
    ) -> PromptVersion:
        """Create and persist a new numbered version for ``prompt_name``."""
        clean_name = prompt_name.strip()
        if not clean_name:
            raise ValueError("prompt_name cannot be empty.")
        if not user_prompt.strip():
            raise ValueError("user_prompt cannot be empty.")

        all_versions = self.list_versions()
        same_name = [v for v in all_versions if v.prompt_name == clean_name]
        next_num = max((v.version_number for v in same_name), default=0) + 1
        slug = "".join(ch if ch.isalnum() else "_" for ch in clean_name.lower()).strip("_")
        version_id = f"{slug}_v{next_num}"

        version = PromptVersion(
            version_id=version_id,
            prompt_name=clean_name,
            version_number=next_num,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            notes=notes.strip(),
            tags=list(tags or []),
        )
        all_versions.append(version)
        save_json(self.storage_path, [v.to_dict() for v in all_versions])
        logger.info("Saved prompt version %s", version.version_id)
        return version

    def delete_version(self, version_id: str) -> bool:
        """Delete a prompt version by ID. Returns True if removed."""
        versions = self.list_versions()
        remaining = [v for v in versions if v.version_id != version_id]
        if len(remaining) == len(versions):
            return False
        save_json(self.storage_path, [v.to_dict() for v in remaining])
        logger.info("Deleted prompt version %s", version_id)
        return True

    @staticmethod
    def compare_versions(
        version_a: PromptVersion, version_b: PromptVersion
    ) -> PromptDiffResult:
        """Compute unified diffs and size deltas between two prompt versions."""
        sys_diff = "\n".join(
            difflib.unified_diff(
                version_a.system_prompt.splitlines(),
                version_b.system_prompt.splitlines(),
                fromfile=f"{version_a.version_id} (system)",
                tofile=f"{version_b.version_id} (system)",
                lineterm="",
            )
        )
        user_diff = "\n".join(
            difflib.unified_diff(
                version_a.user_prompt.splitlines(),
                version_b.user_prompt.splitlines(),
                fromfile=f"{version_a.version_id} (user)",
                tofile=f"{version_b.version_id} (user)",
                lineterm="",
            )
        )

        return PromptDiffResult(
            version_a=version_a,
            version_b=version_b,
            system_diff=sys_diff or "(No changes in system prompt)",
            user_diff=user_diff or "(No changes in user prompt)",
            system_word_delta=len(version_b.system_prompt.split())
            - len(version_a.system_prompt.split()),
            user_word_delta=len(version_b.user_prompt.split())
            - len(version_a.user_prompt.split()),
            system_char_delta=len(version_b.system_prompt)
            - len(version_a.system_prompt),
            user_char_delta=len(version_b.user_prompt) - len(version_a.user_prompt),
            identical=(version_a.content_hash == version_b.content_hash),
        )
