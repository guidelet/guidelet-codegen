# Pilot status — 28/10/2026

| Part | Status | Evidence / output |
| --- | --- | --- |
| 0 Configuration and LLM probe | Dừng ở kết nối Ollama; sửa resolve path đã xong | config/settings.py resolves relative OPENR1_ROOT against repo root; 2 regression tests. .env: OLLAMA_URL, OLLAMA_MODEL, JUDGE_URL, JUDGE_API_KEY set; OPENR1_ROOT empty. Pilot explicitly falls back to the dataset path supplied in the task. |
| 1 Local data survey | Xong | _probe/data_survey.md; schemas and per-shard row counts, exact-key joins, CRLF counts |
| 2 HTTP judge | Xong | _probe/openapi.json; _probe/judge_sample.json; docs/judge-http-contract.md; HTTP client and anonymized fixtures |
| 3 P1–P6 implementation | Xong; test bằng mock | scripts/pilot_codegen.py; codegen/pilot.py; codegen/data.py; fidelity metrics and prompt/schema files |
| 4 Two-problem smoke | Dừng ở P2 vì Ollama offline | runs/20261028-smoke-2/report.md, metrics.json, JSONL, raw/P2; _probe/smoke_stdout.txt |

No push and no 10-problem run. No old Ollama/SSH adapter imports in the pilot.
48 unit tests pass, using mock LLM/HTTP judge and synthetic Parquet data.
Executed on Python 3.14; all Python files also parse with Python 3.11 grammar.
Dependency consistency check passes. Repo has no HEAD commit yet: manifest
git_commit is null; dirty state and source hashes are recorded, no commit invented.

## Dataset summary

- Verifiable: 8,760 rows / 8,760 unique IDs, 10 train shards plus 1 test shard.
- Selected accepted: 42,467 rows, all verdict OK, 42,467 distinct submission IDs.
- Exact join: 8,760 problems have >=1 AC and 8,759 have >=2 AC (any language).
- Python/PyPy 3: 133 problems have >=1 AC; 63 have >=2 AC.
- 1,948 AC submission rows refer to IDs absent from the verifiable subset.
- Rating 800–1600 with official_tests: 3,843. Constraint-evidence heuristic:
  3,831; final stdio/non-null-limit eligibility in P1: 3,810.
- 187,618 official tests inspected; every test has CRLF in input or output.
- No constraints column exists. Preserve input_format, with digit/inequality
  evidence as a documented heuristic. Do not replace official_tests by examples.

## Judge verification

GET OpenAPI succeeded. Exactly one live POST was used for the initial probe:
`mode=ONLINE_JUDGE`, `language=python3`, sum code, limits 1000 ms / 256 MB.
Test sum-ac: input `1 2\n`, expected `3\n` → AC.
Test sum-wa: input `5 5\n`, expected `11\n`, stdout `10\n` → WA.
No additional live judge POST was made by the failed smoke because no code
was generated. Request schema is defined by OpenAPI; response details are
observed in the probe, while OpenAPI itself declares a free-form 200 object.

## LLM probe and smoke

Model: gemma4:31b-cloud, api_style ollama. The local endpoint refuses
connections. Recheck took 5.645 seconds; this is failed-request wall time,
not measured model inference latency. Error (no configured URL/key exposed):

```text
LLMTransportError: LLM HTTP request failed: network error; URLError: <urlopen error [WinError 10061] No connection could be made because the target machine actively refused it>
```

Command executed, using .venv:

```powershell
.\.venv\Scripts\python.exe -B scripts/pilot_codegen.py --problems 2 --approaches 3 --run-dir runs/20261028-smoke-2
```

Exit code 1. Relevant original smoke log lines:

```text
2026-10-28 11:09:52,965 ERROR P2 641/A: LLMTransportError
2026-10-28 11:10:08,220 ERROR P2 1225/C: LLMTransportError
```

| Problem | Rating | Available tests | Complete? | A1/A2/A3 names, complexities, expectsFullPass, verdict |
| --- | ---: | ---: | --- | --- |
| 641/A Little Artem and Grasshopper | 1000 | 31 | false | Not generated; P2 transport failure |
| 1225/C p-binary | 1600 | 50 | true | Not generated; P2 transport failure |

Cannot assess distinct ideas or quote ideaSummary without generated approaches.
JSON-valid planned records 0/6 reflect transport failure, not observed invalid
model JSON. AC and fidelity are N/A (0/0). P3/P4/P5 files are empty; P6 records
the failures rather than fabricating judgments.

One raw P2 response artifact:
`runs/20261028-smoke-2/raw/P2/641_A/17bf2830f9c44ad6a4cee397295f279a.response.txt`
contains 0 bytes (no HTTP response). Corresponding raw requests and metadata
are saved alongside it. There is no P5 raw response: no valid code reached P5.

P6-only replay succeeded without network. After Ollama becomes available,
resume the same selected problems with P2–P6, keeping seed/temperature:

```powershell
.\.venv\Scripts\python.exe scripts/pilot_codegen.py --problems 2 --approaches 3 --steps P2,P3,P4,P5,P6 --run-dir runs/20261028-smoke-2
```
