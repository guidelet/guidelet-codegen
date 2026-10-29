# Pilot code generation report

| Metric | Result |
| --- | --- |
| json_valid_rate | 0/6 (0.0%) |
| code_valid_rate | 0/0 (N/A) |
| judge_coverage | 0/0 (N/A) |
| ac_rate | 0/0 (N/A) |
| adjusted_correct_rate | 0/0 (N/A) |
| concept_match_rate | 0/0 (N/A) |
| complexity_match_rate | 0/0 (N/A) |
| fidelity_coverage | 0/0 (N/A) |

Expected TLE: 0; verdict distribution (per code):
- AC: 0/0 (N/A)
- WA: 0/0 (N/A)
- RE: 0/0 (N/A)
- TLE: 0/0 (N/A)

Distinct approaches: {'average': 0.0, 'min': 0, 'max': 0}
Errors: {'approach': 6, 'code': 0, 'judge': 0, 'fidelity': 0}; mock judge records: 0

Parameters (proposed, uncalibrated): {'concept_threshold': 0.5, 'dedup_threshold': 0.8, 'expectsFullPass': 'model-proposed boolean; uncalibrated', 'thresholds_calibrated': False}

| Problem | Distinct/valid | AC/judged | Tests | Complete official suite? |
| --- | --- | --- | --- | --- |
| 641/A | 0/0 | 0/0 | 31 | False |
| 1225/C | 0/0 | 0/0 | 50 | True |

| Problem / approach | Name | timeTypical | expectsFullPass | Verdict | Concept / complexity match |
| --- | --- | --- | --- | --- | --- |
| 641/A / A1 | N/A | N/A | N/A | LLMTransportError: LLM HTTP request failed: network error | N/A / N/A |
| 641/A / A2 | N/A | N/A | N/A | LLMTransportError: LLM HTTP request failed: network error | N/A / N/A |
| 641/A / A3 | N/A | N/A | N/A | LLMTransportError: LLM HTTP request failed: network error | N/A / N/A |
| 1225/C / A1 | N/A | N/A | N/A | LLMTransportError: LLM HTTP request failed: network error | N/A / N/A |
| 1225/C / A2 | N/A | N/A | N/A | LLMTransportError: LLM HTTP request failed: network error | N/A / N/A |
| 1225/C / A3 | N/A | N/A | N/A | LLMTransportError: LLM HTTP request failed: network error | N/A / N/A |

Limitations:

- AC applies only to the available official_tests subset using TOKEN comparison.
- JSON validity uses planned approach records; transport failures count as failed attempts, not observed malformed JSON.
- Mock judgments and infrastructure errors are excluded from verdict denominators; see judge_coverage.
- Concept aliases and complexity normalization are heuristics; thresholds and expectsFullPass are uncalibrated.
