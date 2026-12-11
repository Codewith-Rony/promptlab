"""Tests for deterministic heuristic scoring formulas and weights."""

from __future__ import annotations

from evaluation.hallucination_checks import run_all_hallucination_checks
from evaluation.scoring import CRITERIA_NAMES, ScoringConfig, compute_heuristic_scores


def test_scoring_rewards_grounded_compliant_response() -> None:
    ctx = "EdgeGateway v4 supports TLS 1.2 and TLS 1.3 only."
    exp = "EdgeGateway v4 supports TLS 1.2 and TLS 1.3."
    constraints = {"must_include": ["TLS 1.2", "TLS 1.3"]}
    resp = "EdgeGateway v4 supports TLS 1.2 and TLS 1.3."

    findings = run_all_hallucination_checks(
        response_text=resp,
        user_input="Which TLS versions are supported?",
        reference_context=ctx,
        expected_answer=exp,
        expected_constraints=constraints,
    )
    breakdown = compute_heuristic_scores(
        response_text=resp,
        findings=findings,
        user_input="Which TLS versions are supported?",
        reference_context=ctx,
        expected_answer=exp,
        expected_constraints=constraints,
    )
    assert set(breakdown.scores.keys()) == set(CRITERIA_NAMES)
    assert breakdown.overall_score >= 0.85
    assert breakdown.score_source == "deterministic_heuristic"


def test_scoring_penalizes_hallucinated_and_malformed_response() -> None:
    ctx = "Refunds are issued within 30 days for Enterprise plans."
    exp = "Refunds are issued within 30 days."
    constraints = {"format": "json", "required_json_keys": ["days"]}
    bad_resp = "Enterprise refunds take 90 days according to Benchmark Corp 2099."

    findings = run_all_hallucination_checks(
        response_text=bad_resp,
        user_input="Refund window?",
        reference_context=ctx,
        expected_answer=exp,
        expected_constraints=constraints,
    )
    breakdown = compute_heuristic_scores(
        response_text=bad_resp,
        findings=findings,
        user_input="Refund window?",
        reference_context=ctx,
        expected_answer=exp,
        expected_constraints=constraints,
    )
    assert breakdown.scores["instruction_following"] < 0.70
    assert breakdown.scores["factual_correctness"] < 0.70
    assert breakdown.overall_score < 0.70


def test_custom_scoring_weights_normalize_to_one() -> None:
    cfg = ScoringConfig(
        weights={
            "relevance": 2.0,
            "factual_correctness": 2.0,
            "completeness": 1.0,
            "instruction_following": 1.0,
            "consistency": 1.0,
            "response_clarity": 1.0,
        }
    )
    norm = cfg.normalized_weights()
    assert abs(sum(norm.values()) - 1.0) < 1e-6
    assert norm["relevance"] == 0.25
