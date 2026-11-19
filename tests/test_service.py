"""Service tests: TestClient + fake generator/clock/probe; no network (T3)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from codegen.service.api import create_app
from codegen.service.jobs import JobService
from codegen.service.ports import (
    GenerationError,
    GenerationOutcome,
    JudgeUnavailableError,
)
from codegen.service.schemas import (
    Approach,
    ApproachRequestBody,
    DependencyHealth,
    Job,
    JobStatus,
    RoundVerdict,
)
from codegen.service.settings import ServiceSettings, ServiceSettingsError
from codegen.service.store import FileJobStore

KEY = "k" * 40
AUTH = {"X-API-Key": KEY}


class FakeClock:
    def __init__(self) -> None:
        self.t = datetime(2026, 11, 20, 8, 0, tzinfo=UTC)

    def now(self) -> datetime:
        self.t += timedelta(seconds=1)
        return self.t


class FakeProbe:
    def __init__(self, ok: bool = True) -> None:
        self.ok = ok

    def check(self) -> DependencyHealth:
        if self.ok:
            return DependencyHealth(status="ok")
        return DependencyHealth(status="error", detail="ConnectTimeout")


class FakeGenerator:
    def __init__(self, error: GenerationError | None = None) -> None:
        self.error = error
        self.seen_status: list[JobStatus] = []
        self.store: FileJobStore | None = None

    def generate(self, request: ApproachRequestBody) -> GenerationOutcome:
        if self.store is not None:
            self.seen_status = [j.status for j in self.store.all()]
        if self.error is not None:
            raise self.error
        return GenerationOutcome(
            approaches=[
                Approach(
                    name="Greedy",
                    ideaSummary="sort then sweep",
                    requiredConcepts=["greedy", "library-sort"],
                    prerequisiteLevel="L3",
                    timeTypical="O(n log n)",
                    timeWorst="O(n log n)",
                    spaceWorst="O(n)",
                    expectsFullPass=True,
                    unmappedConcepts=[],
                    code="print(1)",
                    rounds=[RoundVerdict(round=1, verdict="AC")],
                )
            ],
            model_id="fake-model",
            revision="r1",
            serving_mode="api",
            prompt_version="p1",
        )


def body(**options: Any) -> dict[str, Any]:
    return {
        "problem": {
            "statement": "Print 1.",
            "examples": [{"input": "", "output": "1\n"}],
            "time_limit_ms": 1000,
            "memory_limit_mb": 256,
        },
        "language": "python3",
        "n_approaches": 1,
        "options": options,
    }


class Env:
    def __init__(self, tmp: Path, gen: FakeGenerator, probe: FakeProbe, qmax: int):
        self.store = FileJobStore(tmp)
        gen.store = self.store
        self.service = JobService(gen, self.store, FakeClock(), qmax)
        self.service.recover()
        self.client = TestClient(
            create_app(self.service, probe, KEY, {"model_id": "fake-model"})
        )


@pytest.fixture
def env(tmp_path: Path) -> Iterator[Env]:
    yield Env(tmp_path, FakeGenerator(), FakeProbe(), 2)


def test_submit_run_succeed(env: Env) -> None:
    r = env.client.post("/v1/approaches", json=body(), headers=AUTH)
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    assert env.client.get(f"/v1/jobs/{job_id}", headers=AUTH).json()["status"] == (
        "queued"
    )
    assert env.service.run_next()
    gen = env.service._generator
    assert isinstance(gen, FakeGenerator)
    assert gen.seen_status == [JobStatus.RUNNING]
    data = env.client.get(f"/v1/jobs/{job_id}", headers=AUTH).json()
    assert data["status"] == "succeeded"
    assert data["model_id"] == "fake-model"
    assert data["prompt_version"] == "p1"
    assert data["result"]["approaches"][0]["rounds"][0]["verdict"] == "AC"
    assert data["error"] is None
    assert data["started_at"] < data["finished_at"]


def test_job_failed_when_judge_down(tmp_path: Path) -> None:
    gen = FakeGenerator(JudgeUnavailableError("judge timeout"))
    e = Env(tmp_path, gen, FakeProbe(), 2)
    job_id = e.client.post("/v1/approaches", json=body(), headers=AUTH).json()["job_id"]
    e.service.run_next()
    data = e.client.get(f"/v1/jobs/{job_id}", headers=AUTH).json()
    assert data["status"] == "failed"
    assert data["error"] == {"code": "JUDGE_UNAVAILABLE", "message": "judge timeout"}


def test_harness_requires_feedback(env: Env) -> None:
    r = env.client.post("/v1/approaches", json=body(harness=True), headers=AUTH)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "INVALID_PROBLEM"
    ok = body(harness=True, harness_feedback="failing_test", harness_rounds=3)
    ok["problem"]["tests"] = [{"input": "", "output": "1\n"}]
    assert env.client.post("/v1/approaches", json=ok, headers=AUTH).status_code == 202


@pytest.mark.parametrize(
    ("tests", "rounds"), [(None, 2), ([], 2), ([{"input": "", "output": "1"}], 4)]
)
def test_harness_requires_tests_and_round_cap(
    env: Env, tests: list[dict[str, str]] | None, rounds: int
) -> None:
    b = body(harness=True, harness_feedback="verdict_only", harness_rounds=rounds)
    b["problem"]["tests"] = tests
    r = env.client.post("/v1/approaches", json=b, headers=AUTH)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "INVALID_PROBLEM"


def test_harness_rounds_default_two() -> None:
    assert ApproachRequestBody.model_validate(body()).options.harness_rounds == 2


def test_healthz_probe_exception_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class Boom:
        def check(self) -> DependencyHealth:
            raise RuntimeError("boom")

    e = Env(tmp_path, FakeGenerator(), FakeProbe(), 2)
    client = TestClient(create_app(e.service, Boom(), KEY, {"model_id": "m"}))
    r = client.get("/healthz")
    assert r.status_code == 503
    assert r.json()["judge"] == {"status": "error", "detail": "RuntimeError"}
    assert "judge health probe raised" in caplog.text


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_unauthorized(env: Env, headers: dict[str, str]) -> None:
    r = env.client.post("/v1/approaches", json=body(), headers=headers)
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "UNAUTHORIZED"
    assert env.client.get("/v1/jobs/x", headers=headers).status_code == 401


def test_job_not_found(env: Env) -> None:
    for jid in ["0" * 32, "not-a-job"]:
        r = env.client.get(f"/v1/jobs/{jid}", headers=AUTH)
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "JOB_NOT_FOUND"


def test_queue_full(env: Env) -> None:
    for _ in range(2):
        assert (
            env.client.post("/v1/approaches", json=body(), headers=AUTH).status_code
            == 202
        )
    r = env.client.post("/v1/approaches", json=body(), headers=AUTH)
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "QUEUE_FULL"


def test_healthz_ok_and_degraded(tmp_path: Path) -> None:
    ok = Env(tmp_path / "a", FakeGenerator(), FakeProbe(True), 2).client.get("/healthz")
    assert ok.status_code == 200
    assert ok.json()["llm"] == {"model_id": "fake-model"}
    assert KEY not in ok.text
    bad = Env(tmp_path / "b", FakeGenerator(), FakeProbe(False), 2).client.get(
        "/healthz"
    )
    assert bad.status_code == 503
    assert bad.json()["judge"] == {"status": "error", "detail": "ConnectTimeout"}


def test_restart_marks_running_interrupted(tmp_path: Path) -> None:
    store = FileJobStore(tmp_path)
    req = ApproachRequestBody.model_validate(body())
    t = datetime(2026, 11, 20, tzinfo=UTC)
    store.save(
        Job(job_id="a" * 32, status=JobStatus.RUNNING, created_at=t, request=req)
    )
    store.save(Job(job_id="b" * 32, status=JobStatus.QUEUED, created_at=t, request=req))
    e = Env(tmp_path, FakeGenerator(), FakeProbe(), 2)
    a = e.client.get(f"/v1/jobs/{'a' * 32}", headers=AUTH).json()
    assert a["status"] == "failed"
    assert a["error"]["code"] == "INTERRUPTED"
    assert e.service.queue_depth == 1
    e.service.run_next()
    assert e.store.get("b" * 32).status is JobStatus.SUCCEEDED  # type: ignore[union-attr]
    assert e.service.run_next() is False


def test_settings_require_key_and_hide_it() -> None:
    with pytest.raises(ServiceSettingsError):
        ServiceSettings.from_env({"JUDGE_URL": "http://j", "LLM_MODEL": "m"})
    s = ServiceSettings.from_env(
        {"SERVICE_API_KEY": KEY, "JUDGE_URL": "http://j/", "LLM_MODEL": "m"}
    )
    assert s.judge_url == "http://j"
    assert s.judge_health_path == "/healthz"
    assert KEY not in repr(s)
    with pytest.raises(ServiceSettingsError, match="LLM_MODEL"):
        ServiceSettings.from_env(
            {"SERVICE_API_KEY": KEY, "JUDGE_URL": "http://j", "OLLAMA_MODEL": "m"}
        )
