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


def test_harness_rounds_default_from_settings() -> None:
    from unittest.mock import Mock

    from codegen.service.adapters import FacadeApproachGenerator

    req = ApproachRequestBody.model_validate(body())
    assert req.options.harness_rounds is None

    s_default = ServiceSettings.from_env(
        {
            "SERVICE_API_KEY": KEY,
            "JUDGE_URL": "http://j",
            "JUDGE_API_KEY": "jk",
            "LLM_MODEL": "m",
        }
    )
    assert s_default.harness_rounds == 1

    s_custom = ServiceSettings.from_env(
        {
            "SERVICE_API_KEY": KEY,
            "JUDGE_URL": "http://j",
            "JUDGE_API_KEY": "jk",
            "LLM_MODEL": "m",
            "SERVICE_HARNESS_ROUNDS": "3",
        }
    )
    assert s_custom.harness_rounds == 3

    with pytest.raises(ServiceSettingsError, match="SERVICE_HARNESS_ROUNDS"):
        ServiceSettings.from_env(
            {
                "SERVICE_API_KEY": KEY,
                "JUDGE_URL": "http://j",
                "JUDGE_API_KEY": "jk",
                "LLM_MODEL": "m",
                "SERVICE_HARNESS_ROUNDS": "4",
            }
        )

    facade = Mock()
    facade.generate_approaches.return_value = Mock(
        approaches=[],
        model_id="m",
        revision="r",
        serving_mode="api",
        prompt_version={},
        reference_provider=None,
        reference_ids=[],
    )
    gen = FacadeApproachGenerator(facade, harness_rounds=2)
    h_req = body(harness=True, harness_feedback="verdict_only")
    h_req["problem"]["tests"] = [{"input": "", "output": "1"}]
    gen.generate(ApproachRequestBody.model_validate(h_req))
    assert facade.generate_approaches.call_args[0][0].harness.max_repair_rounds == 2

    h_req["options"]["harness_rounds"] = 3
    gen.generate(ApproachRequestBody.model_validate(h_req))
    assert facade.generate_approaches.call_args[0][0].harness.max_repair_rounds == 3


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
        ServiceSettings.from_env(
            {"JUDGE_URL": "http://j", "JUDGE_API_KEY": "jk", "LLM_MODEL": "m"}
        )
    with pytest.raises(ServiceSettingsError, match="JUDGE_API_KEY"):
        ServiceSettings.from_env(
            {"SERVICE_API_KEY": KEY, "JUDGE_URL": "http://j", "LLM_MODEL": "m"}
        )
    s_default = ServiceSettings.from_env(
        {
            "SERVICE_API_KEY": KEY,
            "JUDGE_URL": "http://j/",
            "JUDGE_API_KEY": "jk",
            "LLM_MODEL": "m",
        }
    )
    assert s_default.references_file is None
    assert s_default.references_n == 2
    assert s_default.job_dir == Path("/data/jobs")
    assert s_default.run_dir == Path("/data/runs")
    s = ServiceSettings.from_env(
        {
            "SERVICE_API_KEY": KEY,
            "JUDGE_URL": "http://j/",
            "JUDGE_API_KEY": "jk",
            "LLM_MODEL": "m",
            "SERVICE_RUN_DIR": "/tmp/service-runs",
            "SERVICE_REFERENCES_N": "5",
            "SERVICE_REFERENCES_FILE": "tests/fixtures/references_sample.jsonl",
        }
    )
    assert s.run_dir == Path("/tmp/service-runs")
    assert s.judge_url == "http://j"
    assert s.judge_health_path == "/healthz"
    assert s.references_n == 5
    assert s.references_file == Path("tests/fixtures/references_sample.jsonl")
    assert KEY not in repr(s)
    assert "jk" not in repr(s)
    with pytest.raises(ServiceSettingsError, match="LLM_MODEL"):
        ServiceSettings.from_env(
            {
                "SERVICE_API_KEY": KEY,
                "JUDGE_URL": "http://j",
                "JUDGE_API_KEY": "jk",
                "OLLAMA_MODEL": "m",
            }
        )


def test_facade_adapter_end_to_end_with_fake_llm_and_judge(tmp_path: Path) -> None:
    import json
    from unittest.mock import Mock

    from codegen.facade import CodegenFacade, FacadeConfig
    from codegen.judge.http_client import CaseResult, summarize
    from codegen.service.adapters import FacadeApproachGenerator
    from tests.test_baseline import SAMPLE_APPROACHES

    llm = Mock()
    llm.raw_output_dir = tmp_path / "raw"
    llm.current_step = "unassigned"
    llm.chat.side_effect = [
        json.dumps([SAMPLE_APPROACHES[0]]),
        "```python\nprint(0)\n```",
        "```python\nprint(1)\n```",
    ]
    judge = Mock()
    judge.evaluate.side_effect = [
        summarize([CaseResult("1", "WA", "0\n", "", 5)]),
        summarize([CaseResult("1", "AC", "1\n", "", 4)]),
    ]
    facade = CodegenFacade(
        llm,
        judge,
        config=FacadeConfig(model_id="gemma-4-31b-it", api_style="gemini"),
        clock=lambda: datetime(2026, 11, 20, 9, 0, tzinfo=UTC),
    )
    store = FileJobStore(tmp_path / "jobs")
    service = JobService(FacadeApproachGenerator(facade), store, FakeClock(), 2)
    client = TestClient(create_app(service, FakeProbe(), KEY, {"model_id": "m"}))

    payload = body(harness=True, harness_feedback="failing_test", harness_rounds=2)
    payload["problem"]["tests"] = [{"input": "", "output": "1\n"}]
    r = client.post("/v1/approaches", json=payload, headers=AUTH)
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    assert service.run_next()

    job = client.get(f"/v1/jobs/{job_id}", headers=AUTH).json()
    assert job["status"] == "succeeded"
    assert job["model_id"] == "gemma-4-31b-it"
    assert job["serving_mode"] == "api"
    assert "P2=" in job["prompt_version"]
    assert "P3=" in job["prompt_version"]
    app_item = job["result"]["approaches"][0]
    assert app_item["name"] == SAMPLE_APPROACHES[0]["name"]
    assert app_item["code"].strip() == "print(1)"
    assert [rd["verdict"] for rd in app_item["rounds"]] == ["WA", "AC"]


@pytest.mark.parametrize(
    ("exc_kind", "expected_code"),
    [
        ("judge", "JUDGE_UNAVAILABLE"),
        ("llm", "LLM_UNAVAILABLE"),
        ("quota", "QUOTA_EXHAUSTED"),
        ("invalid", "INVALID_PROBLEM"),
    ],
)
def test_facade_adapter_maps_exceptions(
    tmp_path: Path, exc_kind: str, expected_code: str
) -> None:
    import json
    from unittest.mock import Mock

    from codegen.facade import CodegenFacade, FacadeConfig
    from codegen.judge.http_client import JudgeError
    from codegen.llm.budget import BudgetStop
    from codegen.llm.client import LLMTransportError
    from codegen.service.adapters import FacadeApproachGenerator
    from tests.test_baseline import SAMPLE_APPROACHES

    llm = Mock()
    llm.raw_output_dir = tmp_path / "raw"
    llm.current_step = "unassigned"
    judge: Mock | None = Mock()

    if exc_kind == "llm":
        llm.chat.side_effect = LLMTransportError("network down")
    elif exc_kind == "quota":
        llm.chat.side_effect = BudgetStop("daily quota hit")
    elif exc_kind == "judge":
        llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            "```python\nprint(1)\n```",
        ]
        assert judge is not None
        judge.evaluate.side_effect = JudgeError("judge unreachable")

    facade = CodegenFacade(
        llm,
        judge,
        config=FacadeConfig(model_id="gemma-4-31b-it", api_style="gemini"),
        clock=lambda: datetime(2026, 11, 20, 9, 0, tzinfo=UTC),
    )
    store = FileJobStore(tmp_path / "jobs")
    service = JobService(FacadeApproachGenerator(facade), store, FakeClock(), 2)
    client = TestClient(create_app(service, FakeProbe(), KEY, {"model_id": "m"}))

    payload = body(harness=(exc_kind == "judge"))
    if exc_kind == "invalid":
        payload["problem"]["statement"] = "   "
    if payload["options"]["harness"]:
        payload["options"]["harness_feedback"] = "verdict_only"
        payload["problem"]["tests"] = [{"input": "", "output": "1\n"}]
    job_id = client.post("/v1/approaches", json=payload, headers=AUTH).json()["job_id"]
    assert service.run_next()

    job = client.get(f"/v1/jobs/{job_id}", headers=AUTH).json()
    assert job["status"] == "failed"
    assert job["error"]["code"] == expected_code


def test_references_requires_problem_id(env: Env) -> None:
    r = env.client.post("/v1/approaches", json=body(references=True), headers=AUTH)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "INVALID_PROBLEM"
    blank = body(references=True)
    blank["problem"]["problem_id"] = "   "
    r2 = env.client.post("/v1/approaches", json=blank, headers=AUTH)
    assert r2.status_code == 422
    assert r2.json()["error"]["code"] == "INVALID_PROBLEM"


def test_submit_returns_503_when_references_unavailable(tmp_path: Path) -> None:
    store = FileJobStore(tmp_path / "jobs")
    service = JobService(
        FakeGenerator(), store, FakeClock(), 2, references_available=False
    )
    client = TestClient(create_app(service, FakeProbe(), KEY, {"model_id": "m"}))
    req = body(references=True)
    req["problem"]["problem_id"] = "9000/A"
    r = client.post("/v1/approaches", json=req, headers=AUTH)
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "REFERENCES_UNAVAILABLE"
    assert service.queue_depth == 0
    assert list(store.all()) == []


def test_facade_adapter_references_unavailable_when_unconfigured(
    tmp_path: Path,
) -> None:
    from unittest.mock import Mock

    from codegen.facade import CodegenFacade, FacadeConfig
    from codegen.service.adapters import FacadeApproachGenerator
    from codegen.service.ports import ReferencesUnavailableError

    llm = Mock()
    facade = CodegenFacade(
        llm,
        Mock(),
        config=FacadeConfig(model_id="gemma-4-31b-it", api_style="gemini"),
        clock=lambda: datetime(2026, 11, 20, 9, 0, tzinfo=UTC),
    )
    gen = FacadeApproachGenerator(facade, references_n=3, references_configured=False)
    req = body(references=True)
    req["problem"]["problem_id"] = "9000/A"
    with pytest.raises(ReferencesUnavailableError):
        gen.generate(ApproachRequestBody.model_validate(req))


def _lf_sample_jsonl(tmp_path: Path) -> Path:
    from config.settings import REPO_ROOT

    fixtures = REPO_ROOT / "tests/fixtures"
    dest = tmp_path / "references_sample.jsonl"
    dest.write_bytes(
        (fixtures / "references_sample.jsonl").read_bytes().replace(b"\r\n", b"\n")
    )
    (tmp_path / "references_sample.manifest.json").write_bytes(
        (fixtures / "references_sample.manifest.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    return dest


def test_r1_jsonl_references_sample_end_to_end(tmp_path: Path) -> None:
    import json
    from unittest.mock import Mock

    from codegen.facade import CodegenFacade, FacadeConfig
    from codegen.grounding import resolve_reference_provider
    from codegen.retrieval import JsonlReferenceSource, register_jsonl_provider
    from codegen.service.adapters import FacadeApproachGenerator
    from tests.test_baseline import SAMPLE_APPROACHES

    sample_path = _lf_sample_jsonl(tmp_path)
    register_jsonl_provider()
    llm = Mock()
    llm.raw_output_dir = tmp_path / "raw"
    llm.current_step = "unassigned"
    llm.chat.side_effect = [
        json.dumps([SAMPLE_APPROACHES[0]]),
        "```cpp\nint main() { return 0; }\n```",
        json.dumps([SAMPLE_APPROACHES[0]]),
        "```python\nprint(1)\n```",
    ]
    facades: dict[str, CodegenFacade] = {}
    for lang in ("cpp17", "python3"):
        provider = resolve_reference_provider(
            "jsonl", path=sample_path, limit=2, language=lang
        )
        assert isinstance(provider, JsonlReferenceSource)
        provider.validate_ready()
        facades[lang] = CodegenFacade(
            llm,
            Mock(),
            reference_provider=provider,
            config=FacadeConfig(model_id="gemma-4-31b-it", api_style="gemini"),
            clock=lambda: datetime(2026, 11, 20, 9, 0, tzinfo=UTC),
        )

    store = FileJobStore(tmp_path / "jobs")
    service = JobService(
        FacadeApproachGenerator(facades, references_n=2, references_configured=True),
        store,
        FakeClock(),
        4,
        references_available=True,
    )
    client = TestClient(create_app(service, FakeProbe(), KEY, {"model_id": "m"}))

    jobs: dict[str, dict[str, Any]] = {}
    for lang in ("cpp17", "python3"):
        req = body(references=True)
        req["language"] = lang
        req["problem"]["problem_id"] = "9000/A"
        r = client.post("/v1/approaches", json=req, headers=AUTH)
        assert r.status_code == 202
        assert service.run_next()
        job = client.get(f"/v1/jobs/{r.json()['job_id']}", headers=AUTH).json()
        assert job["status"] == "succeeded"
        assert job["reference_provider"] == "jsonl"
        jobs[lang] = job

    assert jobs["cpp17"]["reference_ids"] == ["sub_003", "sub_001"]
    assert jobs["python3"]["reference_ids"] == ["sub_005"]
    prompts = [call.args[0] for call in llm.chat.call_args_list]
    assert "sub_001" in prompts[0] and "sub_003" in prompts[0]
    assert "sub_005" in prompts[2]


def test_build_app_validates_references_manifest_at_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codegen.service.app import build_app

    monkeypatch.setenv("LLM_URL", "https://example.invalid")
    monkeypatch.setenv("LLM_API_STYLE", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemma-4-31b-it")
    monkeypatch.setenv("GOOGLE_API_KEY", "gkey")

    good = ServiceSettings(
        api_key=KEY,
        job_dir=tmp_path / "jobs-good",
        queue_max=2,
        judge_url="http://127.0.0.1:9",
        judge_health_path="/healthz",
        judge_timeout_s=1.0,
        model_id="gemma-4-31b-it",
        judge_api_key="jkey",
        references_n=2,
        references_file=_lf_sample_jsonl(tmp_path),
    )
    app = build_app(good)
    assert app is not None

    bad_jsonl = tmp_path / "no_manifest.jsonl"
    bad_jsonl.write_text("{}\n", encoding="utf-8")
    bad = ServiceSettings(
        api_key=KEY,
        job_dir=tmp_path / "jobs-bad",
        queue_max=2,
        judge_url="http://127.0.0.1:9",
        judge_health_path="/healthz",
        judge_timeout_s=1.0,
        model_id="gemma-4-31b-it",
        judge_api_key="jkey",
        references_n=2,
        references_file=bad_jsonl,
    )
    with pytest.raises(ServiceSettingsError, match="manifest"):
        build_app(bad)


def test_facade_adapter_passes_configured_references_n() -> None:
    from unittest.mock import Mock

    from codegen.service.adapters import FacadeApproachGenerator

    facade = Mock()
    facade.generate_approaches.return_value = Mock(
        approaches=[],
        model_id="m",
        revision="r",
        serving_mode="api",
        prompt_version={},
        reference_provider=None,
        reference_ids=[],
    )
    gen = FacadeApproachGenerator(facade, references_n=4, references_configured=True)
    req = body(references=True)
    req["problem"]["problem_id"] = "9000/A"
    gen.generate(ApproachRequestBody.model_validate(req))
    sent_req = facade.generate_approaches.call_args[0][0]
    assert sent_req.references_n == 4


def test_build_app_writes_raw_output_to_service_run_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import time
    from typing import Self

    from codegen.service.app import build_app
    from tests.test_baseline import SAMPLE_APPROACHES

    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    run_dir = tmp_path / "svc-runs"
    monkeypatch.setenv("SERVICE_API_KEY", KEY)
    monkeypatch.setenv("SERVICE_JOB_DIR", str(tmp_path / "svc-jobs"))
    monkeypatch.setenv("SERVICE_RUN_DIR", str(run_dir))
    monkeypatch.setenv("JUDGE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("JUDGE_API_KEY", "jkey")
    monkeypatch.setenv("LLM_URL", "https://example.invalid")
    monkeypatch.setenv("LLM_API_STYLE", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemma-4-31b-it")
    monkeypatch.setenv("GOOGLE_API_KEY", "gkey")

    replies = iter(
        [
            json.dumps([SAMPLE_APPROACHES[0]]),
            "```python\nprint(1)\n```",
        ]
    )

    class FakeResp:
        status = 200
        headers: dict[str, str] = {}

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self) -> bytes:
            payload = {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": next(replies)}]},
                    }
                ]
            }
            return json.dumps(payload).encode("utf-8")

    monkeypatch.setattr("urllib.request.urlopen", lambda *_, **__: FakeResp())

    with TestClient(build_app()) as client:
        r = client.post("/v1/approaches", json=body(), headers=AUTH)
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            data = client.get(f"/v1/jobs/{job_id}", headers=AUTH).json()
            if data["status"] in {"succeeded", "failed"}:
                break
            time.sleep(0.02)

    assert data["status"] == "succeeded"
    assert list((run_dir / "llm").glob("*.request.json"))
    assert not (cwd / "runs").exists()


def test_storage_unavailable_maps_to_internal_error_code(tmp_path: Path) -> None:
    from unittest.mock import Mock

    from codegen.facade import CodegenFacade, FacadeConfig
    from codegen.service.adapters import FacadeApproachGenerator
    from codegen.service.ports import StorageUnavailableError

    llm = Mock()
    llm.chat.side_effect = PermissionError(
        "[Errno 13] Permission denied: '/app/runs/raw/p2.request.json'"
    )
    facade = CodegenFacade(
        llm,
        Mock(),
        config=FacadeConfig(model_id="gemma-4-31b-it", api_style="gemini"),
        clock=lambda: datetime(2026, 11, 20, 9, 0, tzinfo=UTC),
    )
    generator = FacadeApproachGenerator(facade)

    with pytest.raises(StorageUnavailableError) as exc_info:
        generator.generate(ApproachRequestBody.model_validate(body()))
    assert exc_info.value.code == "INTERNAL"

    store = FileJobStore(tmp_path / "jobs")
    service = JobService(generator, store, FakeClock(), 4)
    client = TestClient(create_app(service, FakeProbe(), KEY, {"model_id": "m"}))
    resp = client.post("/v1/approaches", json=body(), headers=AUTH)
    assert resp.status_code == 202
    assert service.run_next()
    job = client.get(f"/v1/jobs/{resp.json()['job_id']}", headers=AUTH).json()
    assert job["status"] == "failed"
    assert job["error"]["code"] == "INTERNAL"


def test_vllm_provenance_in_build_app_and_job_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import time
    from typing import Self

    from codegen.service.app import build_app
    from tests.test_baseline import SAMPLE_APPROACHES

    monkeypatch.setenv("SERVICE_API_KEY", KEY)
    monkeypatch.setenv("SERVICE_JOB_DIR", str(tmp_path / "svc-jobs"))
    monkeypatch.setenv("SERVICE_RUN_DIR", str(tmp_path / "svc-runs"))
    monkeypatch.setenv("JUDGE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("JUDGE_API_KEY", "jkey")
    monkeypatch.setenv("LLM_URL", "http://127.0.0.1:8001/v1")
    monkeypatch.setenv("LLM_API_STYLE", "openai")
    monkeypatch.setenv("LLM_PROVIDER", "vllm")
    monkeypatch.setenv("LLM_MODEL", "google/gemma-4-31B-it")
    monkeypatch.setenv("LLM_MODEL_REVISION", "0def573f")
    monkeypatch.setenv("LLM_QUANTIZATION", "fp8-w8a16-marlin")
    monkeypatch.setenv("LLM_API_KEY_ENV", "VLLM_API_KEY")
    monkeypatch.setenv("VLLM_API_KEY", "vk")

    replies = iter([json.dumps([SAMPLE_APPROACHES[0]]), "```python\nprint(1)\n```"])

    class FakeResp:
        status = 200
        headers: dict[str, str] = {}

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "choices": [
                        {"finish_reason": "stop", "message": {"content": next(replies)}}
                    ]
                }
            ).encode("utf-8")

    monkeypatch.setattr("urllib.request.urlopen", lambda *_, **__: FakeResp())

    with TestClient(build_app()) as client:
        hz = client.get("/healthz").json()
        assert hz["llm"] == {
            "model_id": "google/gemma-4-31B-it",
            "serving_mode": "self-hosted-vllm",
        }
        r = client.post("/v1/approaches", json=body(), headers=AUTH)
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            data = client.get(f"/v1/jobs/{job_id}", headers=AUTH).json()
            if data["status"] in {"succeeded", "failed"}:
                break
            time.sleep(0.02)

    assert data["status"] == "succeeded"
    assert data["serving_mode"] == "self-hosted-vllm"
    assert data["revision"] == "google/gemma-4-31B-it@0def573f"
