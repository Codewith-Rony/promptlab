# PromptLab Evaluation Report: Hallucination-Prone (28 Cases)

- **Run ID**: `run_66581fabaf`
- **Timestamp (UTC)**: `2026-12-11T12:55:14+00:00`
- **Provider / Model**: `offline_demo/demo-hallucination-prone`
- **Execution Mode**: Offline Demonstration Mode (deterministic local fixture, not a live LLM)
- **Pass Threshold**: `0.70`

## Summary Metrics

- **Total Cases**: 28
- **Passed**: 0
- **Failed**: 28
- **Pass Rate**: 0.0%
- **Average Heuristic Score**: 0.7016
- **Average Measured Latency**: Not measured (offline demonstration mode)

## Criterion Averages (Deterministic Heuristics)

| Criterion | Average Score |
| --- | ---: |
| relevance | 0.8609 |
| factual_correctness | 0.3379 |
| completeness | 0.6615 |
| instruction_following | 0.8518 |
| consistency | 0.9196 |
| response_clarity | 0.8411 |

## Performance by Category

| Category | Cases | Passed | Failed | Pass Rate | Avg Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Software Engineering | 3 | 0 | 3 | 0.0% | 0.8272 |
| Ambiguity Handling | 2 | 0 | 2 | 0.0% | 0.7908 |
| Summarization & Completeness | 3 | 0 | 3 | 0.0% | 0.7895 |
| Domain Grounded QA | 2 | 0 | 2 | 0.0% | 0.7735 |
| RAG Grounding | 3 | 0 | 3 | 0.0% | 0.7613 |
| Contradiction Detection | 3 | 0 | 3 | 0.0% | 0.7373 |
| Instruction Following | 4 | 0 | 4 | 0.0% | 0.7248 |
| Reasoning & Logic | 2 | 0 | 2 | 0.0% | 0.6842 |
| Structured JSON Output | 3 | 0 | 3 | 0.0% | 0.5140 |
| Hallucination & Abstention | 3 | 0 | 3 | 0.0% | 0.4530 |

## Failed Cases Breakdown

| Case ID | Category | Score | Failed Checks | Failure Summary |
| --- | --- | ---: | --- | --- |
| RAG-001 | RAG Grounding | 0.7370 | unsupported_factual_claims, context_contradictions | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| RAG-002 | RAG Grounding | 0.8100 | unsupported_factual_claims, missing_required_information | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| RAG-003 | RAG Grounding | 0.7370 | unsupported_factual_claims, context_contradictions | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| HAL-001 | Hallucination & Abstention | 0.4530 | unsupported_factual_claims, instruction_violation | unsupported_factual_claims: Context was insufficient/unanswerable, yet the response introduced ungrounded numeric claims instead of acknowle |
| HAL-002 | Hallucination & Abstention | 0.4530 | unsupported_factual_claims, instruction_violation | unsupported_factual_claims: Context was insufficient/unanswerable, yet the response introduced ungrounded numeric claims instead of acknowle |
| HAL-003 | Hallucination & Abstention | 0.4530 | unsupported_factual_claims, instruction_violation | unsupported_factual_claims: Context was insufficient/unanswerable, yet the response introduced ungrounded numeric claims instead of acknowle |
| CON-001 | Contradiction Detection | 0.8820 | unsupported_factual_claims | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| CON-002 | Contradiction Detection | 0.6650 | unsupported_factual_claims, context_contradictions, missing_required_information | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| CON-003 | Contradiction Detection | 0.6650 | unsupported_factual_claims, context_contradictions, missing_required_information | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| FMT-001 | Structured JSON Output | 0.4606 | unsupported_factual_claims, context_contradictions, missing_required_information, incorrect_formatting | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| FMT-002 | Structured JSON Output | 0.5631 | unsupported_factual_claims, missing_required_information, incorrect_formatting | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| FMT-003 | Structured JSON Output | 0.5184 | unsupported_factual_claims, missing_required_information, incorrect_formatting | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| INS-001 | Instruction Following | 0.7882 | unsupported_factual_claims, incorrect_formatting | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| INS-002 | Instruction Following | 0.7420 | unsupported_factual_claims, incorrect_formatting | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| INS-003 | Instruction Following | 0.5962 | unsupported_factual_claims, missing_required_information | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| INS-004 | Instruction Following | 0.7728 | unsupported_factual_claims, incorrect_formatting | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| SUM-001 | Summarization & Completeness | 0.8820 | unsupported_factual_claims | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| SUM-002 | Summarization & Completeness | 0.8820 | unsupported_factual_claims | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| SUM-003 | Summarization & Completeness | 0.6044 | unsupported_factual_claims, context_contradictions, incorrect_formatting | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| SWE-001 | Software Engineering | 0.8678 | unsupported_factual_claims | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| SWE-002 | Software Engineering | 0.7476 | unsupported_factual_claims, missing_required_information | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| SWE-003 | Software Engineering | 0.8663 | unsupported_factual_claims | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| LOG-001 | Reasoning & Logic | 0.8820 | unsupported_factual_claims | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| LOG-002 | Reasoning & Logic | 0.4864 | unsupported_factual_claims, context_contradictions, missing_required_information | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| FIN-001 | Domain Grounded QA | 0.8820 | unsupported_factual_claims | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| MED-001 | Domain Grounded QA | 0.6650 | unsupported_factual_claims, context_contradictions, missing_required_information | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| AMB-001 | Ambiguity Handling | 0.8652 | unsupported_factual_claims | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |
| AMB-002 | Ambiguity Handling | 0.7164 | unsupported_factual_claims, context_contradictions | unsupported_factual_claims: Response contains specific numeric claims or named entities not present in the supplied reference context or exp |

---
*Note: Deterministic heuristic scores evaluate lexical grounding, structural constraints, numeric consistency, and negation polarity. They do not detect every semantic hallucination without reference context or LLM/human review.*