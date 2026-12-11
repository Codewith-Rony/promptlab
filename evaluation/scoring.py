"""Deterministic evaluation scoring formulas for PromptLab."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from evaluation.hallucination_checks import (
    UNCERTAINTY_PHRASES,
    FailureFinding,
    normalize_tokens,
)

CRITERIA_NAMES: Tuple[str, ...] = (
    "relevance",
    "factual_correctness",
    "completeness",
    "instruction_following",
    "consistency",
    "response_clarity",
)

DEFAULT_CRITERIA_WEIGHTS: Dict[str, float] = {
    "relevance": 0.18,
    "factual_correctness": 0.24,
    "completeness": 0.18,
    "instruction_following": 0.20,
    "consistency": 0.10,
    "response_clarity": 0.10,
}


@dataclass
class ScoringConfig:
    """Configurable weights and pass threshold for deterministic evaluation."""

    weights: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_CRITERIA_WEIGHTS)
    )
    pass_threshold: float = 0.70
    fail_on_critical_finding: bool = True

    def normalized_weights(self) -> Dict[str, float]:
        """Normalize active criterion weights so they sum to 1.0."""
        filtered = {k: max(0.0, float(v)) for k, v in self.weights.items() if k in CRITERIA_NAMES}
        total = sum(filtered.values())
        if total <= 0:
            return dict(DEFAULT_CRITERIA_WEIGHTS)
        return {k: v / total for k, v in filtered.items()}


@dataclass
class HeuristicScoreBreakdown:
    """Detailed deterministic scores and calculation rationale."""

    scores: Dict[str, float]
    overall_score: float
    weights_used: Dict[str, float]
    score_source: str = "deterministic_heuristic"
    notes: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize score breakdown to dictionary."""
        return asdict(self)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return round(max(low, min(high, value)), 4)


def score_relevance(
    response_text: str,
    user_input: str = "",
    expected_answer: str = "",
    reference_context: str = "",
    expected_constraints: Optional[Dict[str, Any]] = None,
) -> tuple[float, str]:
    """Measure topical alignment between response and query / expected concepts."""
    if not response_text.strip():
        return 0.0, "Empty response."

    constraints = expected_constraints or {}
    if constraints.get("must_acknowledge_uncertainty"):
        lower_resp = response_text.lower()
        if any(phrase in lower_resp for phrase in UNCERTAINTY_PHRASES):
            return 1.0, "Directly addressed unanswerable query by acknowledging uncertainty."
        return 0.35, "Failed to recognize that query is unanswerable from context."

    resp_tokens = set(normalize_tokens(response_text))
    target_source = " ".join(part for part in (user_input, expected_answer) if part)
    target_tokens = list(dict.fromkeys(normalize_tokens(target_source)))

    if not target_tokens:
        return 0.75, "Baseline score; no query or expected-answer keywords available."

    overlap = sum(1 for tok in target_tokens if tok in resp_tokens)
    keyword_recall = overlap / len(target_tokens)

    # Also reward overlap with reference_context if provided
    context_bonus = 0.0
    if reference_context.strip():
        ctx_tokens = set(normalize_tokens(reference_context))
        if ctx_tokens and resp_tokens:
            ctx_precision = len(resp_tokens & ctx_tokens) / len(resp_tokens)
            context_bonus = 0.25 * min(1.0, ctx_precision * 1.5)

    # Combine recall (scaled generously since synonyms/concise answers exist) + grounding bonus
    score = _clamp(min(1.0, keyword_recall * 1.35 + 0.15 + context_bonus))
    return score, f"Matched {overlap}/{len(target_tokens)} key query/expected terms."


def score_factual_correctness(
    response_text: str,
    findings: Sequence[FailureFinding],
    reference_context: str = "",
    expected_answer: str = "",
    expected_constraints: Optional[Dict[str, Any]] = None,
) -> tuple[float, str]:
    """Score factual grounding using reference overlap and hallucination findings."""
    if not response_text.strip():
        return 0.0, "Empty response."

    constraints = expected_constraints or {}
    findings_by_name = {f.check_name: f for f in findings}

    unsupported = findings_by_name.get("unsupported_factual_claims")
    contradiction = findings_by_name.get("context_contradictions")

    if constraints.get("must_acknowledge_uncertainty"):
        if unsupported and not unsupported.passed:
            return 0.15, "Hallucinated claims instead of abstaining on unanswerable context."
        return 1.0, "Abstained accurately without fabricating unsupported facts."

    has_ground_truth = bool(reference_context.strip() or expected_answer.strip())
    if not has_ground_truth:
        return 0.70, "Neutral baseline (0.70): no reference_context or expected_answer supplied."

    gt_text = f"{reference_context} {expected_answer}".strip()
    gt_tokens = list(dict.fromkeys(normalize_tokens(gt_text)))
    resp_tokens = set(normalize_tokens(response_text))

    overlap_ratio = (
        sum(1 for tok in gt_tokens if tok in resp_tokens) / len(gt_tokens)
        if gt_tokens
        else 0.5
    )
    score = 0.55 + 0.45 * min(1.0, overlap_ratio * 1.6)

    penalties: List[str] = []
    if unsupported and not unsupported.passed:
        penalty = 0.45 if unsupported.severity == "critical" else 0.25
        score -= penalty
        penalties.append(f"unsupported claims (-{penalty:.2f})")

    if contradiction and not contradiction.passed:
        score -= 0.50
        penalties.append("context contradiction (-0.50)")

    note = (
        "Penalties applied: " + ", ".join(penalties)
        if penalties
        else "Grounded in reference context/expected answer with no detected contradictions."
    )
    return _clamp(score), note


def score_completeness(
    response_text: str,
    findings: Sequence[FailureFinding],
    expected_answer: str = "",
    evaluation_criteria: Optional[Sequence[str]] = None,
    expected_constraints: Optional[Dict[str, Any]] = None,
) -> tuple[float, str]:
    """Measure coverage of required terms, JSON fields, and expected concepts."""
    if not response_text.strip():
        return 0.0, "Empty response."

    constraints = expected_constraints or {}
    if constraints.get("must_acknowledge_uncertainty"):
        lower_resp = response_text.lower()
        if any(phrase in lower_resp for phrase in UNCERTAINTY_PHRASES):
            return 1.0, "Complete abstention statement provided."
        return 0.30, "Did not explicitly state what information is missing."

    resp_lower = response_text.lower()
    resp_tokens = set(normalize_tokens(response_text))

    checks_total = 0
    checks_passed = 0.0

    must_include = [str(item) for item in (constraints.get("must_include") or [])]
    for item in must_include:
        checks_total += 1
        if item.lower() in resp_lower:
            checks_passed += 1.0

    required_keys = [str(k) for k in (constraints.get("required_json_keys") or [])]
    if required_keys:
        try:
            parsed = json.loads(response_text.strip())
            for key in required_keys:
                checks_total += 1
                if isinstance(parsed, dict) and key in parsed and parsed[key] not in (None, ""):
                    checks_passed += 1.0
        except json.JSONDecodeError:
            checks_total += len(required_keys)

    if expected_answer.strip():
        exp_tokens = list(dict.fromkeys(normalize_tokens(expected_answer)))
        if exp_tokens:
            checks_total += 1
            coverage = sum(1 for tok in exp_tokens if tok in resp_tokens) / len(exp_tokens)
            checks_passed += min(1.0, coverage * 1.25)

    if checks_total == 0:
        # Fallback to length-based completeness when no explicit target is provided
        word_count = len(response_text.split())
        if word_count >= 15:
            return 0.85, "Substantive length with no missing-info flags."
        return _clamp(0.45 + 0.025 * word_count), "Short response without explicit completeness targets."

    score = checks_passed / checks_total
    missing_finding = next(
        (f for f in findings if f.check_name == "missing_required_information"), None
    )
    if missing_finding and not missing_finding.passed and score > 0.65:
        score = min(score, 0.60)

    return _clamp(score), f"Completeness score across {checks_total} requirement checks."


def score_instruction_following(
    response_text: str,
    findings: Sequence[FailureFinding],
    expected_constraints: Optional[Dict[str, Any]] = None,
) -> tuple[float, str]:
    """Score strict adherence to format, length, exclusion, and system instructions."""
    if not response_text.strip():
        return 0.0, "Empty response."

    findings_by_name = {f.check_name: f for f in findings}
    fmt_finding = findings_by_name.get("incorrect_formatting")
    instr_finding = findings_by_name.get("instruction_violation")

    score = 1.0
    reasons: List[str] = []

    if fmt_finding and not fmt_finding.passed:
        penalty = min(0.75, 0.35 * max(1, len(fmt_finding.evidence)))
        score -= penalty
        reasons.append(f"format/length issues (-{penalty:.2f})")

    if instr_finding and not instr_finding.passed:
        penalty = min(0.80, 0.45 * max(1, len(instr_finding.evidence)))
        score -= penalty
        reasons.append(f"instruction violations (-{penalty:.2f})")

    if not reasons:
        constraints = expected_constraints or {}
        if constraints:
            return 1.0, "Satisfied all configured format and instruction constraints."
        return 0.90, "No instruction or formatting violations detected."

    return _clamp(score), "Penalties: " + ", ".join(reasons)


def score_consistency(
    response_text: str,
    findings: Sequence[FailureFinding],
) -> tuple[float, str]:
    """Score internal logical consistency and cross-run stability."""
    if not response_text.strip():
        return 0.0, "Empty response."

    inc_finding = next(
        (f for f in findings if f.check_name == "internal_inconsistency"), None
    )
    contra_finding = next(
        (f for f in findings if f.check_name == "context_contradictions"), None
    )

    score = 1.0
    notes: List[str] = []
    if inc_finding and not inc_finding.passed:
        penalty = min(0.65, 0.30 * max(1, len(inc_finding.evidence)))
        score -= penalty
        notes.append(f"internal inconsistency (-{penalty:.2f})")

    if contra_finding and not contra_finding.passed:
        score -= 0.25
        notes.append("external context conflict (-0.25)")

    if not notes:
        return 1.0, "Internally consistent with no repetition or self-contradictions."
    return _clamp(score), "Penalties: " + ", ".join(notes)


def score_response_clarity(
    response_text: str,
    expected_constraints: Optional[Dict[str, Any]] = None,
) -> tuple[float, str]:
    """Assess structural clarity, readability, and absence of garbled output."""
    stripped = response_text.strip()
    if not stripped:
        return 0.0, "Empty response."

    constraints = expected_constraints or {}
    fmt = str(constraints.get("format") or "").lower()

    # Valid JSON is clear and machine-readable when JSON was requested
    if fmt == "json":
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, (dict, list)) and len(parsed) > 0:
                return 0.95, "Clean, valid non-empty JSON structure."
            return 0.70, "Valid JSON but empty structure."
        except json.JSONDecodeError:
            return 0.35, "Malformed JSON degrades structural clarity."

    words = stripped.split()
    word_count = len(words)
    if word_count < 3:
        return 0.45, "Extremely terse output (< 3 words)."

    sentences = [s.strip() for s in re.split(r"[.!?]+|\n+", stripped) if s.strip()]
    avg_sentence_len = word_count / max(1, len(sentences))

    score = 0.90
    notes: List[str] = []

    if avg_sentence_len > 45:
        score -= 0.20
        notes.append("overly long run-on sentences")

    # Excessive uppercase shouting check (excluding short acronyms)
    alpha_chars = [c for c in stripped if c.isalpha()]
    if len(alpha_chars) >= 20:
        upper_ratio = sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
        if upper_ratio > 0.60:
            score -= 0.20
            notes.append("excessive uppercase formatting")

    # Repeated consecutive words (e.g. "the the the")
    if re.search(r"\b(\w+)\s+\1\s+\1\b", stripped.lower()):
        score -= 0.25
        notes.append("repeated consecutive tokens")

    if not notes:
        return _clamp(score), f"Clear structure ({word_count} words, avg {avg_sentence_len:.1f} words/segment)."
    return _clamp(score), "Clarity deductions: " + ", ".join(notes)


def compute_heuristic_scores(
    response_text: str,
    findings: Sequence[FailureFinding],
    user_input: str = "",
    reference_context: str = "",
    expected_answer: str = "",
    evaluation_criteria: Optional[Sequence[str]] = None,
    expected_constraints: Optional[Dict[str, Any]] = None,
    config: Optional[ScoringConfig] = None,
) -> HeuristicScoreBreakdown:
    """Compute all six deterministic criterion scores and the weighted overall score."""
    cfg = config or ScoringConfig()
    weights = cfg.normalized_weights()

    rel_score, rel_note = score_relevance(
        response_text=response_text,
        user_input=user_input,
        expected_answer=expected_answer,
        reference_context=reference_context,
        expected_constraints=expected_constraints,
    )
    fact_score, fact_note = score_factual_correctness(
        response_text=response_text,
        findings=findings,
        reference_context=reference_context,
        expected_answer=expected_answer,
        expected_constraints=expected_constraints,
    )
    comp_score, comp_note = score_completeness(
        response_text=response_text,
        findings=findings,
        expected_answer=expected_answer,
        evaluation_criteria=evaluation_criteria,
        expected_constraints=expected_constraints,
    )
    inst_score, inst_note = score_instruction_following(
        response_text=response_text,
        findings=findings,
        expected_constraints=expected_constraints,
    )
    cons_score, cons_note = score_consistency(
        response_text=response_text,
        findings=findings,
    )
    clar_score, clar_note = score_response_clarity(
        response_text=response_text,
        expected_constraints=expected_constraints,
    )

    scores = {
        "relevance": rel_score,
        "factual_correctness": fact_score,
        "completeness": comp_score,
        "instruction_following": inst_score,
        "consistency": cons_score,
        "response_clarity": clar_score,
    }
    notes = {
        "relevance": rel_note,
        "factual_correctness": fact_note,
        "completeness": comp_note,
        "instruction_following": inst_note,
        "consistency": cons_note,
        "response_clarity": clar_note,
    }

    overall = round(
        sum(scores[criterion] * weights[criterion] for criterion in CRITERIA_NAMES), 4
    )
    return HeuristicScoreBreakdown(
        scores=scores,
        overall_score=overall,
        weights_used=weights,
        score_source="deterministic_heuristic",
        notes=notes,
    )
