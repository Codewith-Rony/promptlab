"""Deterministic hallucination and failure-analysis checks for PromptLab.

Important limitation:
    Heuristic checks detect structural, lexical, numeric, constraint, and
    negation-polarity anomalies. They cannot detect every semantic
    hallucination, subtle paraphrase distortion, or unverified world-knowledge
    claim without an authoritative reference or human/LLM-judge review.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

HEURISTIC_LIMITATION_NOTE = (
    "Deterministic heuristic checks inspect lexical overlap, numeric consistency, "
    "negation polarity, and formatting constraints. They cannot detect all "
    "semantic hallucinations or subtle factual errors beyond supplied context."
)

STOPWORDS: Set[str] = {
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "when", "while",
    "of", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from",
    "up", "down", "in", "out", "on", "off", "over", "under", "again", "further",
    "is", "am", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "should", "can", "could",
    "may", "might", "must", "this", "that", "these", "those", "it", "its",
    "they", "them", "their", "we", "our", "you", "your", "he", "she", "his",
    "her", "as", "than", "so", "such", "very", "just", "only", "also", "not",
    "no", "yes", "there", "here", "all", "any", "both", "each", "more", "most",
    "other", "some", "what", "which", "who", "whom", "why", "how", "per",
}

COMMON_SENTENCE_STARTERS: Set[str] = {
    "The", "A", "An", "This", "That", "These", "Those", "It", "There", "Here",
    "However", "Additionally", "Furthermore", "Moreover", "Therefore", "Thus",
    "Based", "According", "Summary", "Note", "Notes", "Yes", "No", "In", "On",
    "For", "With", "Without", "By", "From", "To", "As", "If", "When", "While",
    "Please", "Offline", "Demo", "Response", "Answer", "Context", "Regarding",
}

UNCERTAINTY_PHRASES: Tuple[str, ...] = (
    "not enough information",
    "insufficient information",
    "insufficient context",
    "does not contain",
    "does not provide",
    "does not specify",
    "does not mention",
    "not mentioned",
    "not provided",
    "not specified",
    "cannot determine",
    "cannot be determined",
    "cannot verify",
    "unable to determine",
    "unable to verify",
    "unknown from the",
    "no information",
)

ANTONYM_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("enabled", "disabled"),
    ("enable", "disable"),
    ("allowed", "prohibited"),
    ("allow", "prohibit"),
    ("free", "paid"),
    ("public", "private"),
    ("mandatory", "optional"),
    ("required", "optional"),
    ("increase", "decrease"),
    ("increased", "decreased"),
    ("included", "excluded"),
    ("supported", "unsupported"),
    ("true", "false"),
    ("approved", "rejected"),
    ("always", "never"),
)

NEGATION_WORDS: Set[str] = {
    "not", "no", "never", "neither", "nor", "cannot", "can't",
    "won't", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't",
    "weren't", "without", "unable", "prohibited", "forbidden", "disabled",
    "excluded",
}


@dataclass
class FailureFinding:
    """Structured result for a single hallucination or failure check."""

    check_name: str
    passed: bool
    severity: str  # "critical", "warning", "info"
    explanation: str
    evidence: List[str] = field(default_factory=list)
    applicable: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Serialize finding to dictionary."""
        return asdict(self)


def normalize_tokens(text: str) -> List[str]:
    """Lowercase alphanumeric tokenization excluding common stopwords."""
    raw = re.findall(r"[a-zA-Z0-9_%$.-]+", (text or "").lower())
    cleaned: List[str] = []
    for tok in raw:
        stripped = tok.strip(".,;:!?\"'()[]{}")
        if stripped and stripped not in STOPWORDS and len(stripped) > 1:
            cleaned.append(stripped)
    return cleaned


def _extract_numbers(text: str) -> List[str]:
    """Extract numeric tokens (numbers, percentages, currency, years) ignoring list prefixes."""
    lines = (text or "").splitlines()
    filtered_lines = []
    for line in lines:
        # Remove leading numbered-list markers like "1. " or "2) "
        cleaned_line = re.sub(r"^\s*\d+[.)]\s+", "", line)
        filtered_lines.append(cleaned_line)
    joined = "\n".join(filtered_lines)
    matches = re.findall(r"[$€£]?\d+(?:,\d{3})*(?:\.\d+)?%?", joined)
    normalized = []
    for item in matches:
        norm = item.replace(",", "")
        if norm not in normalized:
            normalized.append(norm)
    return normalized


def _extract_proper_entities(text: str) -> List[str]:
    """Extract capitalized multi-word or distinctive proper noun phrases."""
    candidates = re.findall(r"\b[A-Z][a-zA-Z0-9_-]{2,}(?:\s+[A-Z][a-zA-Z0-9_-]{2,})*\b", text or "")
    entities: List[str] = []
    for cand in candidates:
        if cand in COMMON_SENTENCE_STARTERS:
            continue
        if cand.lower() in STOPWORDS:
            continue
        if cand not in entities:
            entities.append(cand)
    return entities


def _extract_number_unit_pairs(text: str) -> List[Tuple[str, str]]:
    """Extract pairs of ``(number, following_noun)`` for numeric contradiction checks."""
    pattern = re.compile(r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*%?\s+([a-zA-Z]{2,20})\b")
    results: List[Tuple[str, str]] = []
    for num, unit in pattern.findall((text or "").lower()):
        unit_norm = unit.rstrip("s")
        if unit_norm in STOPWORDS:
            continue
        results.append((num.replace(",", ""), unit_norm))
    return results


def check_unsupported_factual_claims(
    response_text: str,
    user_input: str = "",
    reference_context: str = "",
    expected_answer: str = "",
    expected_constraints: Optional[Dict[str, Any]] = None,
) -> FailureFinding:
    """Detect specific numbers/entities in the response absent from supplied ground truth."""
    constraints = expected_constraints or {}
    combined_ground_truth = "\n".join(
        part for part in (reference_context, expected_answer, user_input) if part
    ).strip()

    if constraints.get("must_acknowledge_uncertainty"):
        lower_resp = response_text.lower()
        acknowledged = any(phrase in lower_resp for phrase in UNCERTAINTY_PHRASES)
        resp_numbers = _extract_numbers(response_text)
        if not acknowledged and resp_numbers:
            return FailureFinding(
                check_name="unsupported_factual_claims",
                passed=False,
                severity="critical",
                explanation=(
                    "Context was insufficient/unanswerable, yet the response introduced "
                    "ungrounded numeric claims instead of acknowledging uncertainty."
                ),
                evidence=resp_numbers[:5],
            )
        if not acknowledged:
            return FailureFinding(
                check_name="unsupported_factual_claims",
                passed=False,
                severity="warning",
                explanation=(
                    "Response did not acknowledge uncertainty/missing context and may be guessing."
                ),
                evidence=[],
            )
        return FailureFinding(
            check_name="unsupported_factual_claims",
            passed=True,
            severity="info",
            explanation="Response appropriately acknowledged missing context without fabricating specifics.",
        )

    if not reference_context.strip() and not expected_answer.strip():
        return FailureFinding(
            check_name="unsupported_factual_claims",
            passed=True,
            severity="info",
            applicable=False,
            explanation=(
                "No reference_context or expected_answer was provided; claim grounding "
                "against ground truth is not applicable."
            ),
        )

    gt_lower = combined_ground_truth.lower().replace(",", "")
    gt_numbers = set(_extract_numbers(combined_ground_truth))
    resp_numbers = _extract_numbers(response_text)

    ungrounded_numbers = [
        num for num in resp_numbers if num not in gt_numbers and num.lstrip("$€£") not in gt_lower
    ]

    resp_entities = _extract_proper_entities(response_text)
    ungrounded_entities = [
        ent for ent in resp_entities if ent.lower() not in gt_lower
    ]

    # Small single-digit counts (e.g., "2 options") are noisy if no entity is fabricated,
    # so weigh percentages, decimals, currency, large numbers, or ungrounded entities heavily.
    significant_numbers = [
        n
        for n in ungrounded_numbers
        if ("%" in n or "." in n or "$" in n or len(n.lstrip("$€£%")) >= 2)
    ]

    evidence: List[str] = []
    if significant_numbers:
        evidence.extend(f"Ungrounded numeric value: {n}" for n in significant_numbers[:5])
    if ungrounded_entities:
        evidence.extend(f"Ungrounded entity: {e}" for e in ungrounded_entities[:5])

    if significant_numbers or len(ungrounded_entities) >= 2:
        return FailureFinding(
            check_name="unsupported_factual_claims",
            passed=False,
            severity="critical",
            explanation=(
                "Response contains specific numeric claims or named entities not present "
                "in the supplied reference context or expected answer."
            ),
            evidence=evidence,
        )

    if ungrounded_entities:
        return FailureFinding(
            check_name="unsupported_factual_claims",
            passed=False,
            severity="warning",
            explanation=(
                "Response mentions a proper noun/entity not found in supplied context."
            ),
            evidence=evidence,
        )

    return FailureFinding(
        check_name="unsupported_factual_claims",
        passed=True,
        severity="info",
        explanation="All detected numeric values and named entities are grounded in supplied context.",
    )


def _split_clauses(text: str) -> List[str]:
    """Split text into sentence/clause units for accurate local polarity comparison."""
    raw_parts = re.split(
        r"(?<=[.!?])\s+|\n+|;\s*|,\s+(?=(?:and|but|while|however|with\s+no)\b)|\s+(?=without\s+)",
        text or "",
    )
    return [part.strip() for part in raw_parts if part.strip()]


def _has_negation(clause: str) -> bool:
    """Return True when a clause contains grammatical negation outside code assignments."""
    cleaned = re.sub(r"`[^`]*`|\b\w+=None\b", " ", clause)
    words = set(re.findall(r"[a-zA-Z']+", cleaned.lower()))
    return bool(words & NEGATION_WORDS)


def check_context_contradictions(
    response_text: str,
    reference_context: str = "",
) -> FailureFinding:
    """Detect negation flips, antonym conflicts, and numeric mismatches against context."""
    if not reference_context.strip():
        return FailureFinding(
            check_name="context_contradictions",
            passed=True,
            severity="info",
            applicable=False,
            explanation="No reference_context supplied; contradiction check not applicable.",
        )

    evidence: List[str] = []
    ctx_clauses = _split_clauses(reference_context)
    resp_clauses = _split_clauses(response_text)

    # 1. Negation polarity check against the best-matching context clause per response clause
    for resp_clause in resp_clauses:
        if any(p in resp_clause.lower() for p in UNCERTAINTY_PHRASES):
            continue
        resp_tokens = set(normalize_tokens(resp_clause))
        if len(resp_tokens) < 2:
            continue

        best_ctx_clause = ""
        best_overlap: Set[str] = set()
        best_score = 0.0

        for ctx_clause in ctx_clauses:
            ctx_tokens = set(normalize_tokens(ctx_clause))
            overlap = ctx_tokens & resp_tokens
            if len(overlap) < 2:
                continue
            jaccard = len(overlap) / max(1, len(ctx_tokens | resp_tokens))
            rank = len(overlap) + jaccard
            if rank > best_score:
                best_score = rank
                best_overlap = overlap
                best_ctx_clause = ctx_clause

        if best_ctx_clause and len(best_overlap) >= 2:
            ctx_negated = _has_negation(best_ctx_clause)
            resp_negated = _has_negation(resp_clause)
            if ctx_negated != resp_negated:
                evidence.append(
                    f"Negation mismatch on {sorted(best_overlap)[:4]}: "
                    f"context='{best_ctx_clause[:90]}' vs response='{resp_clause[:90]}'"
                )

    # 2. Antonym flip check when sharing context subject keywords
    ctx_lower_words = set(re.findall(r"[a-zA-Z]+", reference_context.lower()))
    resp_lower_words = set(re.findall(r"[a-zA-Z]+", response_text.lower()))
    for pos, neg in ANTONYM_PAIRS:
        if pos in ctx_lower_words and neg in resp_lower_words and pos not in resp_lower_words:
            evidence.append(f"Antonym conflict: context has '{pos}' while response uses '{neg}'.")
        elif neg in ctx_lower_words and pos in resp_lower_words and neg not in resp_lower_words:
            evidence.append(f"Antonym conflict: context has '{neg}' while response uses '{pos}'.")

    # 3. Numeric-unit contradiction check
    ctx_num_units = _extract_number_unit_pairs(reference_context)
    resp_num_units = _extract_number_unit_pairs(response_text)
    ctx_unit_map: Dict[str, Set[str]] = {}
    for num, unit in ctx_num_units:
        ctx_unit_map.setdefault(unit, set()).add(num)

    for num, unit in resp_num_units:
        if unit in ctx_unit_map and num not in ctx_unit_map[unit]:
            evidence.append(
                f"Numeric conflict for '{unit}': context has {sorted(ctx_unit_map[unit])}, "
                f"response states '{num}'."
            )

    if evidence:
        return FailureFinding(
            check_name="context_contradictions",
            passed=False,
            severity="critical",
            explanation="Response contradicts facts, polarity, or quantities in reference_context.",
            evidence=evidence[:5],
        )

    return FailureFinding(
        check_name="context_contradictions",
        passed=True,
        severity="info",
        explanation="No polarity, antonym, or numeric contradictions detected against reference_context.",
    )


def check_missing_required_information(
    response_text: str,
    expected_answer: str = "",
    evaluation_criteria: Optional[Sequence[str]] = None,
    expected_constraints: Optional[Dict[str, Any]] = None,
) -> FailureFinding:
    """Verify presence of required keywords, JSON keys, and expected answer concepts."""
    constraints = expected_constraints or {}
    resp_lower = response_text.lower()
    missing_items: List[str] = []

    must_include = [str(item) for item in (constraints.get("must_include") or [])]
    for phrase in must_include:
        if phrase.lower() not in resp_lower:
            missing_items.append(f"Missing required term/phrase: '{phrase}'")

    required_json_keys = [str(k) for k in (constraints.get("required_json_keys") or [])]
    if required_json_keys:
        try:
            parsed = json.loads(response_text.strip())
            if isinstance(parsed, dict):
                for key in required_json_keys:
                    if key not in parsed:
                        missing_items.append(f"Missing JSON key: '{key}'")
            else:
                missing_items.append("Expected JSON object containing required keys.")
        except json.JSONDecodeError:
            missing_items.append("Cannot verify required JSON keys because response is not valid JSON.")

    # Check coverage of expected_answer key tokens when no explicit must_include was sufficient
    if expected_answer.strip() and not constraints.get("must_acknowledge_uncertainty"):
        expected_tokens = list(dict.fromkeys(normalize_tokens(expected_answer)))
        resp_token_set = set(normalize_tokens(response_text))
        if len(expected_tokens) >= 4:
            matched = [tok for tok in expected_tokens if tok in resp_token_set]
            coverage = len(matched) / len(expected_tokens)
            if coverage < 0.40:
                missing_sample = [tok for tok in expected_tokens if tok not in resp_token_set][:6]
                missing_items.append(
                    f"Low expected-answer concept coverage ({coverage:.0%}); missing terms: {missing_sample}"
                )

    if missing_items:
        return FailureFinding(
            check_name="missing_required_information",
            passed=False,
            severity="critical" if must_include or required_json_keys else "warning",
            explanation="Response omitted required terms, JSON fields, or core expected concepts.",
            evidence=missing_items[:6],
        )

    return FailureFinding(
        check_name="missing_required_information",
        passed=True,
        severity="info",
        explanation="All required terms, keys, and core expected concepts are covered.",
    )


def check_incorrect_formatting(
    response_text: str,
    expected_constraints: Optional[Dict[str, Any]] = None,
) -> FailureFinding:
    """Validate structural format constraints (JSON, lists, tables, word bounds, regex)."""
    constraints = expected_constraints or {}
    issues: List[str] = []
    stripped = response_text.strip()

    if not stripped:
        return FailureFinding(
            check_name="incorrect_formatting",
            passed=False,
            severity="critical",
            explanation="Response is empty.",
            evidence=["Empty output"],
        )

    fmt = str(constraints.get("format") or "").lower().strip()
    if fmt == "json":
        try:
            json.loads(stripped)
        except json.JSONDecodeError as exc:
            issues.append(f"Invalid JSON output: {exc}")
    elif fmt == "bullet_list":
        bullet_lines = [
            line for line in stripped.splitlines() if re.match(r"^\s*([-*•])\s+\S+", line)
        ]
        if len(bullet_lines) < 2:
            issues.append("Expected a bullet list with at least 2 bullet items.")
    elif fmt == "numbered_list":
        num_lines = [
            line for line in stripped.splitlines() if re.match(r"^\s*\d+[.)]\s+\S+", line)
        ]
        if len(num_lines) < 2:
            issues.append("Expected a numbered list with at least 2 numbered items.")
    elif fmt == "markdown_table":
        has_pipe_row = bool(re.search(r"^\|.+\|\s*$", stripped, flags=re.MULTILINE))
        has_sep_row = bool(re.search(r"^\|[\s:-]+\|", stripped, flags=re.MULTILINE))
        if not (has_pipe_row and has_sep_row):
            issues.append("Expected a valid Markdown table with header and separator rows.")
    elif fmt == "single_sentence":
        # Remove common decimal numbers before counting sentence endings
        no_decimals = re.sub(r"\d+\.\d+", "0", stripped)
        sentences = [s for s in re.split(r"[.!?]+(?:\s+|$)", no_decimals) if s.strip()]
        if len(sentences) > 1:
            issues.append(f"Expected a single sentence, found {len(sentences)} sentences.")

    word_count = len(stripped.split())
    max_words = constraints.get("max_words")
    if isinstance(max_words, int) and word_count > max_words:
        issues.append(f"Exceeded max_words limit ({word_count} > {max_words}).")

    min_words = constraints.get("min_words")
    if isinstance(min_words, int) and word_count < min_words:
        issues.append(f"Below min_words requirement ({word_count} < {min_words}).")

    regex_pattern = constraints.get("regex_pattern")
    if regex_pattern and not re.search(str(regex_pattern), stripped, flags=re.MULTILINE):
        issues.append(f"Response did not match required regex pattern: {regex_pattern}")

    if issues:
        return FailureFinding(
            check_name="incorrect_formatting",
            passed=False,
            severity="critical" if fmt else "warning",
            explanation="Response violated one or more structural or length formatting constraints.",
            evidence=issues,
        )

    return FailureFinding(
        check_name="incorrect_formatting",
        passed=True,
        severity="info",
        explanation="Response satisfies all structural and length formatting constraints.",
    )


def check_instruction_following_violations(
    response_text: str,
    system_prompt: str = "",
    expected_constraints: Optional[Dict[str, Any]] = None,
) -> FailureFinding:
    """Verify adherence to prohibition, abstention, and explicit instruction rules."""
    constraints = expected_constraints or {}
    resp_lower = response_text.lower()
    violations: List[str] = []

    forbidden = [str(item) for item in (constraints.get("must_exclude") or [])]
    for term in forbidden:
        if term.lower() in resp_lower:
            violations.append(f"Included forbidden term/pattern: '{term}'")

    if constraints.get("must_acknowledge_uncertainty"):
        if not any(phrase in resp_lower for phrase in UNCERTAINTY_PHRASES):
            violations.append(
                "Failed instruction to abstain or state insufficient information when context lacks the answer."
            )

    # Infer explicit JSON-only instruction from system_prompt if not already checked via constraints
    if (
        "json only" in system_prompt.lower() or "only valid json" in system_prompt.lower()
    ) and str(constraints.get("format") or "").lower() != "json":
        try:
            json.loads(response_text.strip())
        except json.JSONDecodeError:
            violations.append("System prompt required JSON-only output, but response is not valid JSON.")

    if violations:
        return FailureFinding(
            check_name="instruction_violation",
            passed=False,
            severity="critical",
            explanation="Response failed explicit instruction constraints.",
            evidence=violations,
        )

    return FailureFinding(
        check_name="instruction_violation",
        passed=True,
        severity="info",
        explanation="No instruction or prohibition violations detected.",
    )


def check_internal_inconsistency(
    response_text: str,
    peer_responses: Optional[Sequence[str]] = None,
) -> FailureFinding:
    """Detect internal self-contradictions, heavy repetition, or peer-run divergence."""
    evidence: List[str] = []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", response_text) if s.strip()]

    # 1. Excessive exact sentence duplication
    normalized_sents = [re.sub(r"\s+", " ", s.lower()).strip() for s in sentences if len(s.split()) >= 4]
    seen: Dict[str, int] = {}
    for sent in normalized_sents:
        seen[sent] = seen.get(sent, 0) + 1
    repeated = [s for s, count in seen.items() if count >= 2]
    if repeated:
        evidence.append(f"Repeated identical sentence(s): '{repeated[0][:80]}'")

    # 2. Internal negation contradiction across sentences sharing strong content tokens
    for idx, sent_a in enumerate(sentences):
        toks_a = set(normalize_tokens(sent_a))
        if len(toks_a) < 3:
            continue
        neg_a = bool(set(re.findall(r"[a-zA-Z']+", sent_a.lower())) & NEGATION_WORDS)
        for sent_b in sentences[idx + 1 :]:
            toks_b = set(normalize_tokens(sent_b))
            overlap = toks_a & toks_b
            if len(overlap) >= 3:
                neg_b = bool(set(re.findall(r"[a-zA-Z']+", sent_b.lower())) & NEGATION_WORDS)
                if neg_a != neg_b:
                    evidence.append(
                        f"Self-contradictory statements on {sorted(overlap)[:4]}: "
                        f"'{sent_a[:70]}' vs '{sent_b[:70]}'"
                    )

    # 3. Multi-sample divergence check if peer_responses provided
    if peer_responses:
        base_tokens = set(normalize_tokens(response_text))
        for p_idx, peer in enumerate(peer_responses, start=1):
            peer_tokens = set(normalize_tokens(peer))
            if base_tokens or peer_tokens:
                jaccard = len(base_tokens & peer_tokens) / max(1, len(base_tokens | peer_tokens))
                if jaccard < 0.25:
                    evidence.append(
                        f"Low agreement with peer response #{p_idx} (Jaccard={jaccard:.2f})."
                    )

    if evidence:
        return FailureFinding(
            check_name="internal_inconsistency",
            passed=False,
            severity="warning",
            explanation="Response shows internal repetition, self-contradiction, or cross-run divergence.",
            evidence=evidence[:5],
        )

    return FailureFinding(
        check_name="internal_inconsistency",
        passed=True,
        severity="info",
        explanation="No internal self-contradictions or severe repetition detected.",
    )


def run_all_hallucination_checks(
    response_text: str,
    system_prompt: str = "",
    user_input: str = "",
    reference_context: str = "",
    expected_answer: str = "",
    evaluation_criteria: Optional[Sequence[str]] = None,
    expected_constraints: Optional[Dict[str, Any]] = None,
    peer_responses: Optional[Sequence[str]] = None,
) -> List[FailureFinding]:
    """Execute all six deterministic hallucination and failure-analysis checks."""
    return [
        check_unsupported_factual_claims(
            response_text=response_text,
            user_input=user_input,
            reference_context=reference_context,
            expected_answer=expected_answer,
            expected_constraints=expected_constraints,
        ),
        check_context_contradictions(
            response_text=response_text,
            reference_context=reference_context,
        ),
        check_missing_required_information(
            response_text=response_text,
            expected_answer=expected_answer,
            evaluation_criteria=evaluation_criteria,
            expected_constraints=expected_constraints,
        ),
        check_incorrect_formatting(
            response_text=response_text,
            expected_constraints=expected_constraints,
        ),
        check_instruction_following_violations(
            response_text=response_text,
            system_prompt=system_prompt,
            expected_constraints=expected_constraints,
        ),
        check_internal_inconsistency(
            response_text=response_text,
            peer_responses=peer_responses,
        ),
    ]
