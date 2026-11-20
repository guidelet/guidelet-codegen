"""Hợp đồng lấy từ OpenAPI service đang chạy, 28/10/2026; khác fd07178.

POST /v1/judge/evaluate was verified with one AC and one WA test. OpenAPI
specifies the request; response fields follow that anonymized live sample.
No implementation is copied from remote_judge.py (which uses SSH).
"""

from __future__ import annotations

import http.client
import json
import logging
import math
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Literal, TypedDict, Unpack, cast

LOG = logging.getLogger(__name__)

Verdict = Literal["AC", "WA", "CE", "RE", "TLE", "MLE", "OLE"]
VERDICTS: tuple[Verdict, ...] = ("AC", "WA", "CE", "RE", "TLE", "MLE", "OLE")
MAX_TESTS = 200
MAX_SOURCE = 65536
DEFAULT_MAX_TEST_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_REQUEST_BYTES = 64 * 1024 * 1024
DEFAULT_BUSY_MAX_WAIT_SECONDS = 300.0


def empty_counts() -> dict[str, int]:
    """Return a zero-initialized count mapping for all supported judge verdicts."""
    return {name: 0 for name in VERDICTS}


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
    compile_error: str | None = None
    contract_version: str | None = None

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "verdict": self.verdict,
            "counts": dict(self.counts),
            "results": [asdict(row) for row in self.results],
            "is_mock": self.is_mock,
        }
        if self.compile_error is not None:
            payload["compile_error"] = self.compile_error
        return payload


class JudgeError(RuntimeError):
    """HTTP/network/protocol failure; never mistaken for a solution verdict."""


class JudgeConfigError(ValueError):
    """Missing or invalid judge configuration."""


def resolve_judge_host(env: Mapping[str, str]) -> str:
    """Return required JUDGE_HOST provenance identifier for real-judge runs."""
    host = env.get("JUDGE_HOST", "").strip()
    if not host:
        raise JudgeConfigError(
            "Missing required environment variable: JUDGE_HOST "
            "(e.g. 'a6000' or 'gpu3') when running with a real judge"
        )
    return host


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


def summarize(
    results: list[CaseResult],
    *,
    is_mock: bool = False,
    compile_error: str | None = None,
    contract_version: str | None = None,
) -> JudgeResult:
    counts = Counter(row.verdict for row in results)
    verdict: Verdict | None = (
        next((row.verdict for row in results if row.verdict != "AC"), "AC")
        if results
        else None
    )
    return JudgeResult(
        verdict,
        {name: counts[name] for name in VERDICTS},
        results,
        is_mock,
        compile_error=compile_error,
        contract_version=contract_version,
    )


def _get_header_ci(headers: object, name: str) -> str | None:
    if headers is None:
        return None
    if isinstance(headers, Mapping):
        lower = name.lower()
        for key, value in headers.items():
            if isinstance(key, str) and key.lower() == lower:
                return str(value)
        return None
    getter = getattr(headers, "get", None)
    if callable(getter):
        val = getter(name)
        return str(val) if val is not None else None
    return None


def _parse_retry_after(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        seconds = float(raw.strip())
    except ValueError:
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


def _env_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as error:
        raise JudgeConfigError(f"{name} must be a positive integer") from error


def _env_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as error:
        raise JudgeConfigError(f"{name} must be a finite number") from error


class HTTPJudgeOptions(TypedDict, total=False):
    timeout_seconds: float
    max_attempts: int
    backoff_seconds: float
    batch_size: int
    max_test_bytes: int
    max_request_bytes: int
    busy_max_wait_seconds: float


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
        max_test_bytes: int = DEFAULT_MAX_TEST_BYTES,
        max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
        busy_max_wait_seconds: float = DEFAULT_BUSY_MAX_WAIT_SECONDS,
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
        if type(max_test_bytes) is not int or max_test_bytes < 1:
            raise ValueError("max_test_bytes must be a positive integer")
        if type(max_request_bytes) is not int or max_request_bytes < 1:
            raise ValueError("max_request_bytes must be a positive integer")
        if not math.isfinite(busy_max_wait_seconds) or busy_max_wait_seconds < 0:
            raise ValueError("busy_max_wait_seconds must be finite and nonnegative")
        self.url = url.rstrip("/") + "/v1/judge/evaluate"
        self._api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts
        self.backoff_seconds = backoff_seconds
        self.batch_size = batch_size
        self.max_test_bytes = max_test_bytes
        self.max_request_bytes = max_request_bytes
        self.busy_max_wait_seconds = busy_max_wait_seconds
        self.last_contract_version: str | None = None

    @classmethod
    def from_env(cls, **options: Unpack[HTTPJudgeOptions]) -> HTTPJudgeClient:
        options.setdefault(
            "max_test_bytes",
            _env_int(os.environ, "JUDGE_MAX_TEST_BYTES", DEFAULT_MAX_TEST_BYTES),
        )
        options.setdefault(
            "max_request_bytes",
            _env_int(os.environ, "JUDGE_MAX_REQUEST_BYTES", DEFAULT_MAX_REQUEST_BYTES),
        )
        options.setdefault(
            "busy_max_wait_seconds",
            _env_float(
                os.environ,
                "JUDGE_BUSY_MAX_WAIT_SECONDS",
                DEFAULT_BUSY_MAX_WAIT_SECONDS,
            ),
        )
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
        if (
            not source
            or len(source) > MAX_SOURCE
            or len(source.encode("utf-8")) > MAX_SOURCE
        ):
            raise ValueError("source must contain 1..65536 bytes/characters")
        if not 1 <= len(language) <= 30:
            raise ValueError("language must contain 1..30 characters")
        normalized = []
        for test in tests:
            row = test if isinstance(test, JudgeTest) else JudgeTest(**test)
            if not isinstance(row.id, str) or not 1 <= len(row.id) <= 100:
                raise ValueError("Test id must contain 1..100 characters")
            if not isinstance(row.input_text, str) or not isinstance(
                row.expected_output, str
            ):
                raise ValueError("Test input/output must be strings")
            norm_input = normalize_newlines(row.input_text)
            norm_expected = normalize_newlines(row.expected_output)
            if (
                len(norm_input.encode("utf-8")) + len(norm_expected.encode("utf-8"))
                > self.max_test_bytes
            ):
                raise ValueError(
                    f"Test {row.id!r} input/output exceeds max_test_bytes "
                    f"({self.max_test_bytes})"
                )
            normalized.append(JudgeTest(row.id, norm_input, norm_expected))
        if len({test.id for test in normalized}) != len(normalized):
            raise ValueError("Test IDs must be unique")
        time_ms, memory_mb = clamp_limits(time_limit_ms, memory_limit_mb)
        norm_source = normalize_newlines(source)
        results: list[CaseResult] = []
        first_compile_error: str | None = None
        first_contract_version: str | None = None
        for start in range(0, len(normalized), self.batch_size):
            batch = normalized[start : start + self.batch_size]
            payload = {
                "mode": "ONLINE_JUDGE",
                "language": language,
                "source": norm_source,
                "timeLimitMs": time_ms,
                "memoryLimitMb": memory_mb,
                "checkerType": "TOKEN",
                "tests": [asdict(test) for test in batch],
            }
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if len(body) > self.max_request_bytes:
                raise ValueError(
                    f"Judge request body ({len(body)} bytes) exceeds "
                    f"max_request_bytes ({self.max_request_bytes})"
                )
            response = self._post_bytes(body)
            if not isinstance(response, dict):
                raise JudgeError("Judge response has missing or mismatched results")
            raw_contract_version = response.get("contractVersion")
            if raw_contract_version is not None:
                if (
                    not isinstance(raw_contract_version, str)
                    or not raw_contract_version.strip()
                ):
                    raise JudgeError(
                        "Judge response contractVersion must be a non-empty string or null"
                    )
                batch_contract_version = raw_contract_version.strip()
                self.last_contract_version = batch_contract_version
                if first_contract_version is None:
                    first_contract_version = batch_contract_version
            raw_compile_error = response.get("compileError")
            if raw_compile_error is not None and not isinstance(raw_compile_error, str):
                raise JudgeError("Judge response compileError must be a string or null")
            batch_compile_error = (
                normalize_newlines(raw_compile_error) if raw_compile_error else None
            )
            if batch_compile_error is not None and first_compile_error is None:
                first_compile_error = batch_compile_error

            raw_verdict = response.get("verdict")
            if raw_verdict is not None and raw_verdict not in VERDICTS:
                raise JudgeError("Judge response contains an unsupported verdict")

            rows = response.get("results")
            if (
                isinstance(rows, list)
                and len(rows) == 0
                and raw_compile_error is not None
                and raw_verdict in (None, "CE")
            ):
                results.extend(
                    CaseResult(
                        test.id,
                        "CE",
                        "",
                        "compilation failed",
                        None,
                    )
                    for test in batch
                )
                continue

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
        return summarize(
            results,
            compile_error=first_compile_error,
            contract_version=first_contract_version,
        )

    def _post(self, payload: dict[str, object]) -> object:
        return self._post_bytes(json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def _post_bytes(self, body: bytes) -> object:
        attempt = 0
        busy_waited = 0.0
        while True:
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
                headers = error.headers
                try:
                    raw_body = error.read(4096) if hasattr(error, "read") else b""
                except OSError:
                    raw_body = b""
                reason = getattr(error, "reason", "") or ""
                error.close()
                error_text = (
                    f"{reason} {raw_body.decode('utf-8', errors='replace')}".lower()
                )
                retry_after = _parse_retry_after(_get_header_ci(headers, "Retry-After"))
                if (
                    status == 503
                    and retry_after is not None
                    and "judge is busy" in error_text
                ):
                    wait_seconds = (
                        retry_after if retry_after > 0 else self.backoff_seconds
                    )
                    if wait_seconds <= 0:
                        wait_seconds = 1.0
                    if busy_waited + wait_seconds > self.busy_max_wait_seconds:
                        raise JudgeError(
                            f"Judge busy after waiting {busy_waited:.1f}s (HTTP 503)"
                        ) from error
                    LOG.warning(
                        "Judge busy (HTTP 503); sleeping %.1fs before retry (waited %.1fs/%.1fs)",
                        wait_seconds,
                        busy_waited,
                        self.busy_max_wait_seconds,
                    )
                    time.sleep(wait_seconds)
                    busy_waited += wait_seconds
                    continue
                attempt += 1
                if not 500 <= status <= 599 or attempt >= self.max_attempts:
                    raise JudgeError(f"Judge HTTP {status}") from error
                time.sleep(self.backoff_seconds * 2 ** (attempt - 1))
            except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
                attempt += 1
                if attempt >= self.max_attempts:
                    raise JudgeError("Judge network failure after retries") from error
                time.sleep(self.backoff_seconds * 2 ** (attempt - 1))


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
