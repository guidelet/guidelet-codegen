# Pilot code generation report

| Metric | Result |
| --- | --- |
| json_valid_rate | 6/6 (100.0%) |
| code_valid_rate | 6/6 (100.0%) |
| judge_coverage | 5/6 (83.3%) |
| ac_rate | 5/5 (100.0%) |
| adjusted_correct_rate | 5/5 (100.0%) |
| concept_match_rate | 1/5 (20.0%) |
| complexity_match_rate | 2/5 (40.0%) |
| fidelity_coverage | 5/6 (83.3%) |

Expected TLE: 0; verdict distribution (per code):
- AC: 5/5 (100.0%)
- WA: 0/5 (0.0%)
- RE: 0/5 (0.0%)
- TLE: 0/5 (0.0%)

Distinct approaches: {'average': 3.0, 'min': 3, 'max': 3}
Errors: {'approach': 0, 'code': 0, 'judge': 1, 'fidelity': 1}; mock judge records: 0

Parameters (proposed, uncalibrated): {'concept_threshold': 0.5, 'dedup_threshold': 0.8, 'expectsFullPass': 'model-proposed boolean; uncalibrated', 'thresholds_calibrated': False}

| Problem | Distinct/valid | AC/judged | Tests | Complete official suite? |
| --- | --- | --- | --- | --- |
| 641/A | 3/3 | 3/3 | 31 | False |
| 1225/C | 3/3 | 2/2 | 50 | True |

| Problem / approach | Name | timeTypical | expectsFullPass | Verdict | Concept / complexity match |
| --- | --- | --- | --- | --- | --- |
| 641/A / A1 | Visited Array Simulation | O(n) | True | AC | N/A / N/A |
| 641/A / A2 | Floyd's Cycle-Finding Algorithm | O(n) | True | AC | False / True |
| 641/A / A3 | Pigeonhole Principle Simulation | O(n) | True | AC | True / True |
| 1225/C / A1 | Linear Search with Popcount | O(k * log(n)) | True | Judge deferred: awaiting new tunnel URL | False / False |
| 1225/C / A2 | Recursive Backtracking | O(k * 31^k) | False | AC | False / False |
| 1225/C / A3 | State-Space BFS | O(31^k) | False | AC | False / False |

Limitations:

- AC applies only to the available official_tests subset using TOKEN comparison.
- JSON validity uses planned approach records; transport failures count as failed attempts, not observed malformed JSON.
- Mock judgments and infrastructure errors are excluded from verdict denominators; see judge_coverage.
- Concept aliases and complexity normalization are heuristics; thresholds and expectsFullPass are uncalibrated.

Model: Gemma 4 31B qua Google AI Studio; module sinh test dùng cùng model qua Ollama Cloud

Model ID: `gemma-4-31b-it`; api_style: `gemini`; thinking: `{'mode': 'provider-default', 'thinkingConfig': None}`.

| Step | HTTP attempts | Input tokens | Output tokens (incl. thought) | Thought tokens | API total tokens | HTTP seconds | Backoff scheduled seconds | 500 / 503 / 429 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P2 | 10 | 1766 | 11395 | 10069 | 13161 | 603.227 | 330 | 5 / 1 / 0 |
| P3 | 26 | 4482 | 49775 | 45939 | 54257 | 2255.909 | 1260 | 16 / 4 / 0 |
| P5 | 17 | 6811 | 13371 | 13071 | 20182 | 817.531 | 555 | 7 / 4 / 0 |
| TOTAL | 53 | 13059 | 74541 | 69079 | 87600 | 3676.667 | 2145 | 28 / 9 / 0 |

Run wall time (includes timestamp estimate for interrupted execution): 6055.785 seconds.
End-to-end elapsed including gaps between executions: 51421.052 seconds.
Token totals include every response with usageMetadata, including failed parses and abnormal finish reasons. HTTP latency includes failed attempts; backoff is separate.
Interrupted attempts: 2; unknown HTTP latencies: 2. These attempts have no measured latency/token usage; token totals may be incomplete.

## Phạm vi chứng cứ

5 verdict được giữ từ 28/10/2026 vì source SHA-256 không đổi; thời điểm chấm gốc nằm trong judge_results.jsonl.
Không coi đây là các lần chấm mới. Code mới chưa được chấm trong lúc chờ URL tunnel.
Hạn chế: 641/A có 31 official_tests nhưng official_tests_complete=false. Chưa thay đề; lọc đề đầy đủ và commit đầu tiên (C2) làm sau smoke.

## Trường hợp tiêu biểu

### 1225/C A3: khai BFS, code dùng k + popcount

Approach: **State-Space BFS**, timeTypical=`O(31^k)`, expectsFullPass=False.
> Treat the problem as a shortest-path search on a graph where each state is defined by (current_sum, num_elements). The starting state is (0, 0). From a state (s, c), we can transition to (s + 2^x + p, c + 1) for any non-negative integer x (typically 0 <= x <= 30). The first time we reach a state where current_sum == n, the current num_elements is the smallest k. Due to the large range of n and the branching factor of 31, the state space is too large for standard BFS.

Kiểm tra code: không có hàng đợi/traversal BFS; code duyệt k và dùng điều kiện popcount(n-k*p) <= k.

```python
    for k in range(1, 100001):
        target = n - k * p
        # bin(target).count('1') is a simple way to calculate popcount in Python.
        if bin(target).count('1') <= k:
            print(k)
```

Judge lịch sử: AC, AC=50/50, judged_at=2026-10-28T17:33:54.437671+07:00. AC không chứng minh code giữ đúng approach.
P5: concept_match=False, complexity_match=False.
Suy luận độc lập (không nhận approach): `{"requiredConcepts": ["Bit Manipulation", "Brute Force", "Popcount"], "timeTypical": "O(log n)", "timeWorst": "O(C log n)"}`.
**P5 bắt đúng** trường hợp lệch approach này.
