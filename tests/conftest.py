"""Pytest fixtures and import path configuration for PromptLab."""

from __future__ import annotations

import sys
from pathlib import Path

PROMPTLAB_ROOT = Path(__file__).resolve().parent.parent
if str(PROMPTLAB_ROOT) not in sys.path:
    sys.path.insert(0, str(PROMPTLAB_ROOT))
