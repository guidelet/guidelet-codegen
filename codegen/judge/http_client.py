"""Hợp đồng lấy từ OpenAPI service đang chạy, 28/10/2026; khác fd07178.

POST /v1/judge/evaluate was verified with one AC and one WA test. OpenAPI
specifies the request; response fields follow that anonymized live sample.
No implementation is copied from remote_judge.py (which uses SSH).
"""

from __future__ import annotations

import http.client
import json
import math
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Literal, TypedDict, Unpack, cast

Verdict = Literal["AC", "WA", "RE", "TLE"]
VERDICTS: tuple[Verdict, ...] = ("AC", "WA", "RE", "TLE")
MAX_TESTS = 200
MAX_SOURCE = 65536


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n")


def clamp_limits(time_limit_ms: int, memory_limit_mb: int) -> tuple[int, int]:
    if type(time_limit_ms) is not int or type(memory_limit_mb) is not int:
        raise ValueError("Time and memory limits must be integers")
    return max(50, min(time_limit_ms, 60000)), max(32, min(memory_limit_mb, 4096))


@dataclass(frozen=True)
class JudgeTest:
    id: str
    input_text: str
    expected_output: str


@dataclass(frozen=True)
class CaseResult:
    id: str
    verdict: Verdict
    stdout: str
    stderr: str
    elapsed_ms: float | None


@dataclass(frozen=True)
class JudgeResult:
    verdict: Verdict | None
    counts: dict[str, int]
    results: list[CaseResult]
    is_mock: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class JudgeError(RuntimeError):
    """HTTP/network/protocol failure; never mistaken for a solution verdict."""


class JudgeConfigError(ValueError):
    """Missing or invalid judge configuration."""


def resolve_judge_mode(mode: str, env: Mapping[str, str]) -> Literal["real", "mock"]:
    """Resolve judge mode against env without silently falling back to mock."""
    if mode == "mock":
        return "mock"
    if mode == "real":
        return "real"
    if mode != "auto":
        raise JudgeConfigError(
            f"Invalid judge_mode: {mode!r}; expected 'auto', 'mock', or 'real'"
        )
    missing = [
        name for name in ("JUDGE_URL", "JUDGE_API_KEY") if not env.get(name, "").strip()
    ]
    if missing:
        raise JudgeConfigError(
            f"Missing required environment variable(s) for --judge-mode auto: "
            f"{', '.join(missing)}. Set them or pass --judge-mode mock."
        )
    return "real"


def summarize(results: list[CaseResult], *, is_mock: bool = False) -> JudgeResult:
    counts = Counter(row.verdict for row in results)
    verdict: Verdict | None = (
        next((row.verdict for row in results if row.verdict != "AC"), "AC")
        if results
        else None
    )
    return JudgeResult(
        verdict, {name: counts[name] for name in VERDICTS}, results, is_mock
    )


class HTTPJudgeOptions(TypedDict, total=False):
    timeout_seconds: float
    max_attempts: int
    backoff_seconds: float
    batch_size: int


class HTTPJudgeClient:
    def __init__(
        self,
        url: str,
        api_key: str,
        *,
        timeout_seconds: float = 180,
        max_attempts: int = 3,
        backoff_seconds: float = 1,
        batch_size: int = MAX_TESTS,
    ) -> None:
        if not url.strip() or not api_key.strip():
            raise ValueError("JUDGE_URL and JUDGE_API_KEY must not be empty")
        if not 1 <= batch_size <= MAX_TESTS or type(batch_size) is not int:
            raise ValueError("batch_size must be between 1 and 200")
        if type(max_attempts) is not int or not 1 <= max_attempts <= 3:
            raise ValueError("max_attempts must be between 1 and 3")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        if not math.isfinite(backoff_seconds) or backoff_seconds < 0:
            raise ValueError("backoff_seconds must be finite and nonnegative")
        self.url = url.rstrip("/") + "/v1/judge/evaluate"
        self._api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts
        self.backoff_seconds = backoff_seconds
        self.batch_size = batch_size

    @classmethod
    def from_env(cls, **options: Unpack[HTTPJudgeOptions]) -> HTTPJudgeClient:
        return cls(
            os.environ.get("JUDGE_URL", ""),
            os.environ.get("JUDGE_API_KEY", ""),
            **options,
        )

    def evaluate(
        self,
        source: str,
        language: str,
        tests: Sequence[JudgeTest | Mapping[str, str]],
        time_limit_ms: int,
        memory_limit_mb: int,
    ) -> JudgeResult:
        if not source or len(source) > MAX_SOURCE:
            raise ValueError("source must contain 1..65536 characters")
        if not 1 <= len(language) <= 30:
            raise ValueError("language must contain 1..30 characters")
        normalized = []
        for test in tests:
            row = test if isinstance(test, JudgeTest) else JudgeTest(**test)
            if not isinstance(row.id, str) or not 1 <= len(row.id) <= 100:
                raise ValueError("Test id must contain 1..100 characters")
            if any(
                not isinstance(value, str) or len(value) > 1000000
                for value in (row.input_text, row.expected_output)
            ):
                raise ValueError(
                    "Test input/output must be strings of at most 1000000 characters"
                )
            normalized.append(
                JudgeTest(
                    row.id,
                    normalize_newlines(row.input_text),
                    normalize_newlines(row.expected_output),
                )
            )
        if len({test.id for test in normalized}) != len(normalized):
            raise ValueError("Test IDs must be unique")
        time_ms, memory_mb = clamp_limits(time_limit_ms, memory_limit_mb)
        results: list[CaseResult] = []
        for start in range(0, len(normalized), self.batch_size):
            batch = normalized[start : start + self.batch_size]
            payload = {
                "mode": "ONLINE_JUDGE",
                "language": language,
                "source": normalize_newlines(source),
                "timeLimitMs": time_ms,
                "memoryLimitMb": memory_mb,
                "checkerType": "TOKEN",
                "tests": [asdict(test) for test in batch],
            }
            response = self._post(payload)
            rows = response.get("results") if isinstance(response, dict) else None
            if not isinstance(rows, list) or len(rows) != len(batch):
                raise JudgeError("Judge response has missing or mismatched results")
            # Match by id, preserving request order even if a service reorders rows.
            by_id = {}
            expected_ids = {test.id for test in batch}
            for row in rows:
                if (
                    not isinstance(row, dict)
                    or not isinstance(row.get("id"), str)
                    or row["id"] in by_id
                    or row["id"] not in expected_ids
                ):
                    raise JudgeError(
                        "Judge response contains invalid/duplicate test IDs"
                    )
                if row.get("verdict") not in VERDICTS:
                    raise JudgeError("Judge response contains an unsupported verdict")
                if not isinstance(row.get("stdout"), str) or not isinstance(
                    row.get("stderr"), str
                ):
                    raise JudgeError("Judge response output fields must be strings")
                elapsed = row.get("elapsedMs")
                if elapsed is not None and (
                    type(elapsed) not in (int, float)
                    or not math.isfinite(elapsed)
                    or elapsed < 0
                ):
                    raise JudgeError(
                        "Judge response elapsedMs must be a nonnegative number"
                    )
                by_id[row["id"]] = CaseResult(
                    row["id"],
                    row["verdict"],
                    normalize_newlines(row["stdout"]),
                    normalize_newlines(row["stderr"]),
                    elapsed,
                )
            results.extend(by_id[test.id] for test in batch)
        return summarize(results)

    def _post(self, payload: dict[str, object]) -> object:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        for attempt in range(self.max_attempts):
            try:
                request = urllib.request.Request(
                    self.url,
                    data=body,
                    method="POST",
                    headers={
                        "Content-Type": "application/json",
                        "X-API-Key": self._api_key,
                    },
                )
                with urllib.request.urlopen(
                    request, timeout=self.timeout_seconds
                ) as response:
                    raw = response.read()
                try:
                    # JSON may be any Python value; callers validate its shape.
                    return cast(object, json.loads(raw))
                except (ValueError, UnicodeError) as error:
                    raise JudgeError("Judge returned invalid JSON") from error
            except urllib.error.HTTPError as error:
                status = error.code
                error.close()
                if not 500 <= status <= 599 or attempt + 1 == self.max_attempts:
                    raise JudgeError(f"Judge HTTP {status}") from error
            except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
                if attempt + 1 == self.max_attempts:
                    raise JudgeError("Judge network failure after retries") from error
            time.sleep(self.backoff_seconds * 2**attempt)
        raise AssertionError("unreachable")


class MockJudgeClient:
    """Offline placeholder; produces no verdicts and is excluded from metrics."""

    def evaluate(
        self,
        source: str,
        language: str,
        tests: Sequence[JudgeTest | Mapping[str, str]],
        time_limit_ms: int,
        memory_limit_mb: int,
    ) -> JudgeResult:
        return summarize([], is_mock=True)


def evaluate(
    source: str,
    language: str,
    tests: Sequence[JudgeTest | Mapping[str, str]],
    time_limit_ms: int,
    memory_limit_mb: int,
) -> JudgeResult:
    return HTTPJudgeClient.from_env().evaluate(
        source, language, tests, time_limit_ms, memory_limit_mb
    )
