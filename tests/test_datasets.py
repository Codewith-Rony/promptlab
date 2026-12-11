"""Tests for EvaluationDataset management and sample dataset validity."""

from __future__ import annotations

from pathlib import Path

import pytest

from datasets.dataset_manager import DatasetManager, EvaluationCase


def test_sample_dataset_has_at_least_25_valid_cases() -> None:
    mgr = DatasetManager()
    cases = mgr.load_cases()
    assert len(cases) >= 25
    ids = [c.test_id for c in cases]
    assert len(ids) == len(set(ids))


def test_dataset_crud_and_failure_promotion(tmp_path: Path) -> None:
    ds_file = tmp_path / "cases.json"
    mgr = DatasetManager(dataset_path=ds_file)

    case = EvaluationCase(
        test_id="TEST-001",
        category="RAG Grounding",
        system_prompt="Answer from context.",
        user_input="What is the SLA?",
        reference_context="SLA is 99.9%.",
        expected_answer="99.9%",
        evaluation_criteria=["States 99.9%"],
        expected_constraints={"must_include": ["99.9%"]},
    )
    mgr.add_case(case)
    assert mgr.get_case("TEST-001") is not None

    with pytest.raises(ValueError):
        mgr.add_case(case, overwrite=False)

    promoted = mgr.add_failure_to_dataset(case, failure_note="Hallucinated 99.99%")
    assert promoted.test_id == "TEST-001_REG"
    assert promoted.severity == "high"
    assert any("Prevent regression" in c for c in promoted.evaluation_criteria)

    assert mgr.delete_case("TEST-001") is True
    assert mgr.get_case("TEST-001") is None
