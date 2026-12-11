"""Evaluation dataset CRUD, validation, filtering, and import/export management."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import get_settings
from utils.data_loader import load_json, save_json
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class EvaluationCase:
    """Single reusable prompt evaluation test case."""

    test_id: str
    category: str
    system_prompt: str
    user_input: str
    reference_context: str = ""
    expected_answer: str = ""
    evaluation_criteria: List[str] = field(default_factory=list)
    expected_constraints: Dict[str, Any] = field(default_factory=dict)
    domain: str = "general"
    severity: str = "medium"

    def validate(self) -> None:
        """Validate mandatory fields on the evaluation case."""
        if not self.test_id.strip():
            raise ValueError("test_id cannot be empty.")
        if not self.category.strip():
            raise ValueError("category cannot be empty.")
        if not self.user_input.strip():
            raise ValueError("user_input cannot be empty.")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize case to JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "EvaluationCase":
        """Create an ``EvaluationCase`` from a dictionary payload."""
        case = cls(
            test_id=str(payload["test_id"]).strip(),
            category=str(payload["category"]).strip(),
            system_prompt=str(payload.get("system_prompt", "")),
            user_input=str(payload["user_input"]),
            reference_context=str(payload.get("reference_context", "")),
            expected_answer=str(payload.get("expected_answer", "")),
            evaluation_criteria=[str(x) for x in (payload.get("evaluation_criteria") or [])],
            expected_constraints=dict(payload.get("expected_constraints") or {}),
            domain=str(payload.get("domain") or "general"),
            severity=str(payload.get("severity") or "medium"),
        )
        case.validate()
        return case


class DatasetManager:
    """Manages reusable evaluation test cases stored in JSON."""

    def __init__(self, dataset_path: Optional[Path] = None) -> None:
        settings = get_settings()
        self.dataset_path = dataset_path or settings.sample_cases_path
        self.dataset_path.parent.mkdir(parents=True, exist_ok=True)

    def load_cases(self) -> List[EvaluationCase]:
        """Load and validate all evaluation cases from disk."""
        raw = load_json(self.dataset_path, default=[])
        if not isinstance(raw, list):
            raise ValueError(f"Expected a JSON list of cases in {self.dataset_path}")
        return [EvaluationCase.from_dict(item) for item in raw]

    def save_cases(self, cases: List[EvaluationCase]) -> None:
        """Persist evaluation cases to disk."""
        for case in cases:
            case.validate()
        save_json(self.dataset_path, [c.to_dict() for c in cases])

    def get_case(self, test_id: str) -> Optional[EvaluationCase]:
        """Return a case matching ``test_id`` or ``None``."""
        for case in self.load_cases():
            if case.test_id == test_id:
                return case
        return None

    def list_categories(self) -> List[str]:
        """Return sorted unique categories present in the dataset."""
        return sorted({case.category for case in self.load_cases()})

    def filter_cases(
        self,
        category: Optional[str] = None,
        domain: Optional[str] = None,
        search_text: Optional[str] = None,
    ) -> List[EvaluationCase]:
        """Filter cases by category, domain, or free-text search."""
        cases = self.load_cases()
        if category and category != "All":
            cases = [c for c in cases if c.category == category]
        if domain and domain != "All":
            cases = [c for c in cases if c.domain == domain]
        if search_text and search_text.strip():
            q = search_text.strip().lower()
            cases = [
                c
                for c in cases
                if q in c.test_id.lower()
                or q in c.user_input.lower()
                or q in c.category.lower()
                or q in c.domain.lower()
            ]
        return cases

    def add_case(self, case: EvaluationCase, overwrite: bool = False) -> EvaluationCase:
        """Add a new evaluation case to the dataset."""
        case.validate()
        cases = self.load_cases()
        existing_idx = next(
            (idx for idx, c in enumerate(cases) if c.test_id == case.test_id), None
        )
        if existing_idx is not None:
            if not overwrite:
                raise ValueError(f"Duplicate test_id '{case.test_id}' already exists.")
            cases[existing_idx] = case
        else:
            cases.append(case)
        self.save_cases(cases)
        logger.info("Saved evaluation case %s", case.test_id)
        return case

    def update_case(self, case: EvaluationCase) -> EvaluationCase:
        """Update an existing evaluation case identified by ``test_id``."""
        case.validate()
        cases = self.load_cases()
        for idx, existing in enumerate(cases):
            if existing.test_id == case.test_id:
                cases[idx] = case
                self.save_cases(cases)
                logger.info("Updated evaluation case %s", case.test_id)
                return case
        raise KeyError(f"Evaluation case '{case.test_id}' not found.")

    def delete_case(self, test_id: str) -> bool:
        """Delete an evaluation case by ``test_id``. Returns True if deleted."""
        cases = self.load_cases()
        remaining = [c for c in cases if c.test_id != test_id]
        if len(remaining) == len(cases):
            return False
        self.save_cases(remaining)
        logger.info("Deleted evaluation case %s", test_id)
        return True

    def add_failure_to_dataset(
        self,
        source_case: EvaluationCase,
        new_test_id: Optional[str] = None,
        failure_note: str = "",
    ) -> EvaluationCase:
        """Clone a discovered failing case into a dedicated regression case."""
        cases = self.load_cases()
        existing_ids = {c.test_id for c in cases}

        candidate_id = new_test_id or f"{source_case.test_id}_REG"
        counter = 1
        while candidate_id in existing_ids:
            counter += 1
            candidate_id = f"{source_case.test_id}_REG_{counter}"

        criteria = list(source_case.evaluation_criteria)
        if failure_note:
            criteria.append(f"Prevent regression: {failure_note}")

        cloned = EvaluationCase(
            test_id=candidate_id,
            category=source_case.category,
            system_prompt=source_case.system_prompt,
            user_input=source_case.user_input,
            reference_context=source_case.reference_context,
            expected_answer=source_case.expected_answer,
            evaluation_criteria=criteria,
            expected_constraints=dict(source_case.expected_constraints),
            domain=source_case.domain,
            severity="high",
        )
        return self.add_case(cloned)

    def import_cases(self, raw_payload: List[Dict[str, Any]], overwrite: bool = False) -> int:
        """Import multiple cases from a parsed JSON list. Returns number imported."""
        count = 0
        for item in raw_payload:
            case = EvaluationCase.from_dict(item)
            self.add_case(case, overwrite=overwrite)
            count += 1
        return count
