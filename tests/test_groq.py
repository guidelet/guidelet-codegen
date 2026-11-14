"""Offline B16 contracts: fake transport, clock, and synthetic snapshot only."""

import io
import json
import os
import traceback
import urllib.error
from dataclasses import replace
from unittest.mock import Mock, patch

import pytest
import test_baseline as fixtures
import test_pilot as pilot_fixtures

from codegen.llm.budget import Budget, BudgetStop, exclusive_lock
from codegen.llm.client import LLMClient, LLMFinishError, LLMTransportError
from codegen.pilot import Pilot, PilotOptions, ProvenanceError, main, safe_error
from config.settings import LLMSettings, SettingsError


class Clock:
    def __init__(self):
        self.value = 1000000.0
        self.pauses = []

    def __call__(self):
        return self.value

    def sleep(self, seconds):
        self.pauses.append(seconds)
        self.value += seconds


class Response(io.BytesIO):
    status = 200

    def __init__(self, *, usage=None, content="answer", headers=None, finish="stop"):
        body = {"choices": [{"message": {"content": content}, "finish_reason": finish}]}
        if usage is not None:
            body["usage"] = {"total_tokens": usage}
        super().__init__(json.dumps(body).encode())
        self.headers = headers or {}


def env(tmp_path):
    return {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "LLM_URL": "https://api.groq.com/openai/v1",
        "LLM_MODEL": "openai/gpt-oss-120b",
        "LLM_API_STYLE": "openai",
        "LLM_PROVIDER": "groq",
        "LLM_API_KEY_ENV": "GROQ_API_KEY",
        "GROQ_API_KEY": "fake-offline-key",
        "LLM_BUDGET_PATH": str(tmp_path / "account-budget.json"),
        "LLM_MAX_OUTPUT_TOKENS": "2048",
        "LLM_REASONING_EFFORT": "low",
    }


def budget(tmp_path, clock, **kwargs):
    return Budget(
        tmp_path / "budget.json",
        scope="test-account",
        clock=clock,
        sleep=clock.sleep,
        **kwargs,
    )


def test_auth_payload_and_no_secret_in_artifacts(tmp_path):
    with patch.dict("os.environ", env(tmp_path), clear=True):
        client = LLMClient.from_env(raw_output_dir=tmp_path / "raw")
        with patch(
            "urllib.request.urlopen", return_value=Response(usage=300)
        ) as transport:
            client.chat("prompt fake-offline-key", "system", 0.2, 42)
        request = transport.call_args.args[0]
        assert request.full_url == "https://api.groq.com/openai/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer fake-offline-key"
        assert "guidelet-codegen" in request.get_header("User-agent")
        payload = json.loads(request.data)
        assert payload["max_completion_tokens"] == 2048
        assert payload["reasoning_effort"] == "low"
        assert payload["temperature"] == 0.2 and payload["seed"] == 42
        assert "fake-offline-key" not in repr(LLMSettings.from_env())
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert b"fake-offline-key" not in path.read_bytes()


@pytest.mark.parametrize("key", ["", "  "])
def test_configured_key_missing_fails_before_transport(tmp_path, key):
    with patch.dict("os.environ", {**env(tmp_path), "GROQ_API_KEY": key}, clear=True):
        with (
            patch("urllib.request.urlopen") as transport,
            pytest.raises(SettingsError, match="GROQ_API_KEY"),
        ):
            LLMClient.from_env()
        transport.assert_not_called()


@pytest.mark.parametrize(
    "options",
    [
        {"max_output_tokens": 0},
        {"max_output_tokens": True},
        {"reasoning_effort": "invalid"},
    ],
)
def test_generation_validation(tmp_path, options):
    with pytest.raises(ValueError):
        LLMClient(
            "http://fake.test", api_style="openai", raw_output_dir=tmp_path, **options
        )


def test_error_trace_and_response_secret_redacted(tmp_path):
    with patch.dict("os.environ", env(tmp_path), clear=True):
        client = LLMClient.from_env(
            raw_output_dir=tmp_path / "raw", transport_attempts=1
        )
        error = urllib.error.HTTPError(
            "https://fake.test",
            401,
            "fake-offline-key",
            {},
            io.BytesIO(b"fake-offline-key"),
        )
        with patch("urllib.request.urlopen", side_effect=error):
            with pytest.raises(LLMTransportError) as caught:
                client.chat("prompt")
        assert "fake-offline-key" not in "".join(
            traceback.format_exception(caught.value)
        )
        assert "fake-offline-key" not in caught.value.detail
        assert "fake-offline-key" not in safe_error(RuntimeError("fake-offline-key"))
    assert all(
        b"fake-offline-key" not in p.read_bytes()
        for p in tmp_path.rglob("*")
        if p.is_file()
    )


def test_minute_pacing_actual_usage_and_restart(tmp_path):
    clock = Clock()
    first = budget(tmp_path, clock, tpm=1200, max_wait=61)
    with first.locked():
        entry = first.reserve(b"{}", 600)  # 1113 reserved
        first.reconcile(entry, b'{"usage":{"total_tokens":600}}', {}, 200)
    second = budget(tmp_path, clock, tpm=1200, max_wait=61)
    with second.locked():
        second.reserve(b"{}", 600)
        assert len(second.state["attempts"]) == 2
    assert 60 <= sum(clock.pauses) < 61
    assert entry["charged"] == 600 and entry["reserved"] == 1113


def test_missing_usage_and_daily_budget_persist(tmp_path):
    clock = Clock()
    first = budget(tmp_path, clock, tpd=1500)
    with first.locked():
        entry = first.reserve(b"{}", 500)
        first.reconcile(entry, b"{}", {}, 200)
    restarted = budget(tmp_path, clock, tpd=1500)
    with restarted.locked(), pytest.raises(BudgetStop, match="86400s"):
        restarted.reserve(b"{}", 500)
    assert entry["charged"] == entry["reserved"]
    assert not clock.pauses
    clock.value += 86401
    with restarted.locked():
        restarted.reserve(b"{}", 500)


def test_daily_request_limit_and_oversized_request(tmp_path):
    clock = Clock()
    quota = budget(tmp_path, clock, rpd=1)
    with quota.locked():
        quota.reserve(b"{}", 1)
        with pytest.raises(BudgetStop, match="86400s"):
            quota.reserve(b"{}", 1)
        with pytest.raises(BudgetStop, match="exceeds"):
            quota.reserve(b"{}", 8000)
    assert len(quota.state["attempts"]) == 1


def test_minute_request_limit_and_concurrency(tmp_path):
    clock = Clock()
    quota = budget(tmp_path, clock, rpm=1, max_wait=61)
    with quota.locked():
        quota.reserve(b"{}", 1)
        with (
            pytest.raises(BudgetStop, match="locked"),
            budget(tmp_path, clock).locked(),
        ):
            pass
        quota.reserve(b"{}", 1)
    assert sum(clock.pauses) >= 60
    with exclusive_lock(tmp_path / "run.lock"):
        with pytest.raises(BudgetStop), exclusive_lock(tmp_path / "run.lock"):
            pass


def test_429_retry_is_reserved_and_respects_cooldown(tmp_path):
    clock = Clock()
    quota = budget(tmp_path, clock)
    client = LLMClient(
        "https://fake.test",
        api_style="openai",
        budget=quota,
        max_output_tokens=100,
        raw_output_dir=tmp_path / "raw",
        backoff_seconds=0,
    )
    error = urllib.error.HTTPError(
        "https://fake.test", 429, "quota", {"Retry-After": "10"}, io.BytesIO(b"quota")
    )
    with (
        patch(
            "urllib.request.urlopen", side_effect=[error, Response(usage=50)]
        ) as transport,
        patch("codegen.llm.client.time.sleep"),
    ):
        assert client.chat("prompt") == "answer"
    assert transport.call_count == 2 and sum(clock.pauses) >= 10
    entries = json.loads(quota.path.read_text(encoding="utf-8"))["attempts"]
    assert entries[0]["charged"] == entries[0]["reserved"]
    assert entries[1]["charged"] == 50


def test_429_unknown_reset_stops_and_persists(tmp_path):
    clock = Clock()
    quota = budget(tmp_path, clock)
    client = LLMClient(
        "http://fake.test",
        api_style="openai",
        budget=quota,
        max_output_tokens=100,
        raw_output_dir=tmp_path / "raw",
    )
    error = urllib.error.HTTPError(
        "http://fake.test", 429, "quota", {}, io.BytesIO(b"quota")
    )
    with patch("urllib.request.urlopen", side_effect=error) as transport:
        with pytest.raises(BudgetStop, match="24h"):
            client.chat("prompt")
    assert transport.call_count == 1
    assert (
        json.loads(quota.path.read_text(encoding="utf-8"))["blocked_until"]
        == clock() + 86400
    )


def test_provider_headers_account_for_external_usage_and_larger_next_request(tmp_path):
    clock = Clock()
    quota = budget(tmp_path, clock, max_wait=0)
    with quota.locked():
        entry = quota.reserve(b"{}", 1)
        quota.reconcile(
            entry,
            b"{}",
            {
                "x-ratelimit-remaining-tokens": "1000",
                "x-ratelimit-reset-tokens": "2m3s",
            },
            200,
        )
    with quota.locked(), pytest.raises(BudgetStop, match="provider"):
        quota.reserve(b"{}", 1000)
    assert not clock.pauses


def test_network_retry_charges_every_attempt_and_output_truncation_is_error(tmp_path):
    clock = Clock()
    quota = budget(tmp_path, clock)
    client = LLMClient(
        "http://fake.test",
        api_style="openai",
        budget=quota,
        max_output_tokens=100,
        raw_output_dir=tmp_path / "raw",
        backoff_seconds=0,
    )
    with patch(
        "urllib.request.urlopen",
        side_effect=[OSError("offline"), Response(finish="length")],
    ):
        with pytest.raises(LLMFinishError):
            client.chat("prompt")
    assert len(json.loads(quota.path.read_text(encoding="utf-8"))["attempts"]) == 2


def make_pilot(tmp_path, llm):
    root, _ = fixtures._write_snapshot(tmp_path / "snapshot")
    return Pilot(
        root,
        tmp_path / "run",
        PilotOptions(
            problems=3,
            approaches=3,
            problem_source="eval-snapshot",
            eval_snapshot_dir=str(root),
            language="cpp17",
        ),
        llm=llm,
    )


def fake_llm():
    llm = Mock()
    llm.chat.side_effect = lambda prompt, *args: (
        json.dumps(pilot_fixtures.APPROACHES)
        if "JSON ARRAY" in prompt
        else "```cpp\nint main() {return 0;}\n```"
    )
    llm.chat_json.return_value = {
        "requiredConcepts": ["single-loop"],
        "unmappedConcepts": [],
        "timeTypical": "O(n)",
        "timeWorst": "O(n)",
    }
    return llm


def test_pipeline_checkpoint_stop_resume_and_export(tmp_path):
    llm = fake_llm()
    pilot = make_pilot(tmp_path, llm)
    with patch.dict("os.environ", env(tmp_path), clear=True):
        pilot.run(["P1", "P2"])
        llm.chat.side_effect = [
            "```cpp\nint main() {return 0;}\n```",
            BudgetStop("daily quota"),
        ]
        with pytest.raises(BudgetStop):
            pilot.run(["P3"])
        saved = pilot.load("P3")[0]
        assert saved["code_valid"] and len(pilot.load("P3")) == 1
        manifest = json.loads(
            (pilot.run_dir / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["generation"]["reasoning_effort"] == "low"
        assert manifest["generation"]["max_completion_tokens"] == 2048
        assert manifest["provider"] == "groq"
        assert manifest["executions"][-1]["step_status"]["P3"] == "incomplete"
        assert manifest["quota_stop"]["reason"].endswith("daily quota")
        llm.chat.side_effect = fake_llm().chat.side_effect
        llm.reset_mock()
        pilot.run(["P2", "P3", "P5"])
        assert llm.chat.call_count == 8  # P2 cached; only eight remaining P3 records.
        assert pilot.load("P3")[0] == saved
        llm.reset_mock()
        pilot.run(["P2", "P3", "P5"])
        llm.chat.assert_not_called()
        llm.chat_json.assert_not_called()
        exported = [
            json.loads(line)
            for line in (pilot.run_dir / "codes_export.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(exported) == 9 and len(exported[0]) == 14
        assert exported[0]["model_id"] == "openai/gpt-oss-120b"
        assert exported[0]["dataset_revision"] == "c68defd4"
        assert exported[0]["language"] == "cpp17"
        assert exported[0]["revision"] == saved["revision"]


@pytest.mark.parametrize(
    "changed",
    [
        {"LLM_MODEL": "other"},
        {"LLM_PROVIDER": "other"},
        {"LLM_URL": "https://other.test/v1"},
        {"LLM_REASONING_EFFORT": "high"},
        {"LLM_MAX_OUTPUT_TOKENS": "1000"},
    ],
)
def test_resume_rejects_mismatched_configuration_without_modification(
    tmp_path, changed
):
    llm = fake_llm()
    pilot = make_pilot(tmp_path, llm)
    with patch.dict("os.environ", env(tmp_path), clear=True):
        pilot.run(["P1", "P2"])
    before = (pilot.run_dir / "manifest.json").read_bytes()
    llm.reset_mock()
    with patch.dict("os.environ", {**env(tmp_path), **changed}, clear=True):
        with pytest.raises(ProvenanceError):
            pilot.run(["P3"])
    assert (pilot.run_dir / "manifest.json").read_bytes() == before
    llm.chat.assert_not_called()


def test_prompt_and_selection_mismatch_rejected(tmp_path):
    pilot = make_pilot(tmp_path, fake_llm())
    with patch.dict("os.environ", env(tmp_path), clear=True):
        pilot.run(["P1"])
        pilot.templates["P3"] += "changed"
        with pytest.raises(ProvenanceError):
            pilot.run(["P3"])
        pilot.templates["P3"] = pilot.templates["P3"].removesuffix("changed")
        pilot.options = replace(pilot.options, seed=999)
        with pytest.raises(ProvenanceError):
            pilot.run(["P3"])


def test_explicit_env_file_and_quota_exit_code(tmp_path):
    config = tmp_path / "groq.env"
    config.write_text("LLM_MODEL=offline-model\n", encoding="utf-8")
    with (
        patch.dict("os.environ", {}, clear=True),
        patch("codegen.pilot.Pilot.run", side_effect=BudgetStop("daily")),
        patch("codegen.pilot.load_dotenv") as load,
    ):
        assert (
            main(
                [
                    "--env-file",
                    str(config),
                    "--run-dir",
                    str(tmp_path / "run"),
                    "--steps",
                    "P6",
                    "--max-output-tokens",
                    "2048",
                    "--reasoning-effort",
                    "low",
                ]
            )
            == 3
        )
        load.assert_called_once_with(config, override=True)


def test_real_client_budget_shared_across_steps_and_recreated_clients(tmp_path):
    clock = Clock()
    with patch.dict("os.environ", env(tmp_path), clear=True):
        first = LLMClient.from_env(budget=budget(tmp_path, clock))
        pilot = make_pilot(tmp_path, first)
        with patch(
            "urllib.request.urlopen",
            side_effect=lambda *a, **k: Response(
                content=json.dumps(pilot_fixtures.APPROACHES), usage=100
            ),
        ):
            pilot.run(["P1", "P2"])
        for step, content in (
            ("P3", "```cpp\nint main(){return 0;}\n```"),
            ("P5", json.dumps(fake_llm().chat_json.return_value)),
        ):
            restarted = LLMClient.from_env(budget=budget(tmp_path, clock))
            pilot._llm = restarted
            with patch(
                "urllib.request.urlopen",
                side_effect=lambda *a, content=content, **k: Response(
                    content=content, usage=100
                ),
            ):
                pilot.run([step])
        entries = json.loads((tmp_path / "budget.json").read_text(encoding="utf-8"))[
            "attempts"
        ]
        assert len(entries) == 21
        assert sum(entry["charged"] for entry in entries) == 2100


@pytest.mark.parametrize("step,flag", [("P2", "json_valid"), ("P5", "inference_valid")])
def test_other_llm_steps_checkpoint_before_quota_stop(tmp_path, step, flag):
    llm = fake_llm()
    pilot = make_pilot(tmp_path, llm)
    with patch.dict("os.environ", env(tmp_path), clear=True):
        if step == "P2":
            pilot.run(["P1"])
            llm.chat.side_effect = [
                json.dumps(pilot_fixtures.APPROACHES),
                BudgetStop("daily"),
            ]
            expected = 3
        else:
            pilot.run(["P1", "P2", "P3"])
            llm.chat_json.side_effect = [
                fake_llm().chat_json.return_value,
                BudgetStop("daily"),
            ]
            expected = 1
        with pytest.raises(BudgetStop):
            pilot.run([step])
        rows = pilot.load(step)
        assert len(rows) == expected and all(row[flag] for row in rows)
        llm.chat.side_effect = fake_llm().chat.side_effect
        llm.chat_json.side_effect = None
        llm.reset_mock()
        pilot.run([step])
        assert all(row[flag] for row in pilot.load(step))
        assert llm.chat.call_count == (2 if step == "P2" else 0)
        assert llm.chat_json.call_count == (8 if step == "P5" else 0)


def test_success_at_unknown_quota_boundary_still_returns_completed_answer(tmp_path):
    clock = Clock()
    quota = budget(tmp_path, clock)
    client = LLMClient(
        "http://fake.test",
        api_style="openai",
        budget=quota,
        max_output_tokens=100,
        raw_output_dir=tmp_path / "raw",
    )
    with patch(
        "urllib.request.urlopen",
        return_value=Response(headers={"x-ratelimit-remaining-requests": "0"}),
    ) as transport:
        assert client.chat("prompt") == "answer"
        with pytest.raises(BudgetStop):
            client.chat("next prompt")
    assert transport.call_count == 1


def test_reporting_preserves_original_generation_provenance(tmp_path):
    pilot = make_pilot(tmp_path, fake_llm())
    with patch.dict("os.environ", env(tmp_path), clear=True):
        pilot.run(["P1", "P2", "P3", "P5"])
    before = json.loads((pilot.run_dir / "manifest.json").read_text(encoding="utf-8"))
    with patch.dict("os.environ", {"PATH": env(tmp_path)["PATH"]}, clear=True):
        pilot.run(["P6"])
    after = json.loads((pilot.run_dir / "manifest.json").read_text(encoding="utf-8"))
    for key in ("model_id", "revision", "provider", "generation", "quota"):
        assert after[key] == before[key]


def test_corrupt_budget_fails_closed_without_reset(tmp_path):
    quota = budget(tmp_path, Clock())
    quota.path.write_text("{broken", encoding="utf-8")
    with pytest.raises(BudgetStop, match="not reset"), quota.locked():
        pass
    assert quota.path.read_text(encoding="utf-8") == "{broken"


def test_explicit_file_overrides_inherited_gemini_configuration(tmp_path):
    config = tmp_path / "groq.env"
    config.write_text(
        "LLM_MODEL=offline-groq\nLLM_API_STYLE=openai\n", encoding="utf-8"
    )
    seen = []

    def observe(*args):
        seen.append((os.environ["LLM_MODEL"], os.environ["LLM_API_STYLE"]))

    with (
        patch.dict(
            "os.environ",
            {"LLM_MODEL": "gemini-inherited", "LLM_API_STYLE": "gemini"},
            clear=True,
        ),
        patch("codegen.pilot.Pilot.run", side_effect=observe),
    ):
        assert (
            main(
                [
                    "--env-file",
                    str(config),
                    "--run-dir",
                    str(tmp_path / "run"),
                    "--steps",
                    "P6",
                ]
            )
            == 0
        )
    assert seen == [("offline-groq", "openai")]
