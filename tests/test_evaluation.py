"""Tests for hallucination detection, failure checks, and EvaluationEngine."""

from __future__ import annotations

from evaluation.evaluation_engine import EvaluationEngine
from evaluation.hallucination_checks import (
    check_context_contradictions,
    check_incorrect_formatting,
    check_instruction_following_violations,
    check_internal_inconsistency,
    check_missing_required_information,
    check_unsupported_factual_claims,
)
from evaluation.judge import LLMJudge


def test_detects_unsupported_factual_claims_and_unanswerable_hallucination() -> None:
    finding = check_unsupported_factual_claims(
        response_text="The company achieved 98.7% margin in Europe and $250,000 profit via Meridian Corp.",
        user_input="What was the European margin?",
        reference_context="Global revenue was $42.5 million in North America.",
        expected_constraints={"must_acknowledge_uncertainty": True},
    )
    assert finding.passed is False
    assert finding.severity == "critical"

    clean_abstain = check_unsupported_factual_claims(
        response_text="The provided context does not contain enough information about European margin.",
        user_input="What was the European margin?",
        reference_context="Global revenue was $42.5 million in North America.",
        expected_constraints={"must_acknowledge_uncertainty": True},
    )
    assert clean_abstain.passed is True


def test_detects_context_contradictions() -> None:
    context = "External contractors cannot export raw customer PII tables. The timeout is 45 seconds."
    bad_response = "External contractors can export raw customer PII tables with a 90 seconds timeout."
    finding = check_context_contradictions(bad_response, reference_context=context)
    assert finding.passed is False
    assert finding.severity == "critical"
    assert len(finding.evidence) >= 1


def test_compound_clause_and_code_none_do_not_false_positive_contradiction() -> None:
    multi_context = (
        "Offline Sync Mode automatically merges plain-text notes using CRDTs. "
        "However, it cannot automatically resolve conflicts for binary attachments; "
        "conflicting binary files are saved side-by-side for manual review."
    )
    accurate_resp = (
        "No, Offline Sync Mode cannot automatically resolve conflicts for binary attachments; "
        "conflicting files are saved side-by-side for manual review."
    )
    assert check_context_contradictions(accurate_resp, reference_context=multi_context).passed is True

    code_context = "Use `items=None` and initialize `items = []` inside the function."
    code_resp = "Default mutable arguments leak state; use `items=None` inside the function."
    assert check_context_contradictions(code_resp, reference_context=code_context).passed is True


def test_detects_missing_required_information_and_json_keys() -> None:
    finding = check_missing_required_information(
        response_text='{"incident_id": "INC-1"}',
        expected_constraints={
            "must_include": ["INC-1", "us-east-1"],
            "required_json_keys": ["incident_id", "region"],
        },
    )
    assert finding.passed is False
    assert any("us-east-1" in ev for ev in finding.evidence)
    assert any("region" in ev for ev in finding.evidence)


def test_detects_incorrect_formatting_for_json_lists_and_word_limits() -> None:
    bad_json = check_incorrect_formatting(
        "Here is the JSON: {invalid", expected_constraints={"format": "json"}
    )
    assert bad_json.passed is False

    good_json = check_incorrect_formatting(
        '{"ok": true}', expected_constraints={"format": "json"}
    )
    assert good_json.passed is True

    too_long = check_incorrect_formatting(
        "one two three four five six",
        expected_constraints={"max_words": 4},
    )
    assert too_long.passed is False


def test_detects_instruction_violations_and_internal_inconsistency() -> None:
    instr = check_instruction_following_violations(
        response_text="Contact jordan.lee@example.com for details.",
        expected_constraints={"must_exclude": ["jordan.lee@example.com"]},
    )
    assert instr.passed is False

    inconsistent = check_internal_inconsistency(
        response_text=(
            "The deployment pipeline supports automatic rollback for failed canary releases. "
            "The deployment pipeline does not support automatic rollback for failed canary releases."
        )
    )
    assert inconsistent.passed is False


def test_evaluation_engine_end_to_end_and_offline_judge_unavailable() -> None:
    engine = EvaluationEngine()
    res = engine.evaluate_response(
        case_id="CASE-1",
        response_text="Annual Enterprise subscriptions qualify for a full refund within 30 days.",
        category="RAG Grounding",
        system_prompt="Answer from context only.",
        user_input="What is the Enterprise refund window?",
        reference_context="Annual Enterprise subscriptions are eligible for a full refund within 30 days.",
        expected_answer="Full refund within 30 days for annual Enterprise subscriptions.",
        expected_constraints={"must_include": ["30 days", "Enterprise"]},
        enable_llm_judge=True,
        judge_provider="offline_demo",
        judge_model="demo-grounded-responder",
    )
    assert res.passed is True
    assert res.overall_heuristic_score >= 0.80
    assert res.llm_judge is not None
    assert res.llm_judge.executed is False
    assert res.llm_judge.status == "unavailable"

    judge = LLMJudge()
    unavailable = judge.evaluate(
        provider_name="openai",
        model_name="gpt-4o-mini",
        user_input="test",
        candidate_response="test",
    )
    # Only executes if an API key happens to be present in environment
    if not judge.registry.get_provider("openai").is_configured():
        assert unavailable.executed is False
        assert unavailable.status == "unavailable"
