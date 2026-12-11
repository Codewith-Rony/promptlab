"""JSON, CSV, and timestamp data-handling utilities for PromptLab."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_json(path: Path, default: Any = None) -> Any:
    """Load JSON data from disk safely.

    Args:
        path: Source JSON file path.
        default: Value to return if the file does not exist.

    Returns:
        Parsed JSON payload or ``default`` when file is missing.

    Raises:
        ValueError: If the file exists but contains invalid JSON.
    """
    if not path.exists():
        return default

    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc


def save_json(path: Path, data: Any) -> None:
    """Write data to a JSON file using UTF-8 encoding and clean formatting.

    Args:
        path: Destination JSON file path.
        data: JSON-serializable Python object.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    tmp_path.replace(path)


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a pandas DataFrame to UTF-8 CSV bytes for downloads."""
    return df.to_csv(index=False).encode("utf-8")
