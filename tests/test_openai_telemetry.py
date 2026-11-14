"""Provider usage survives the full offline client/artifact/report path."""

import io
import json
import urllib.error
from unittest.mock import patch

import pytest
import test_groq as groq

from codegen.llm.client import LLMClient, LLMFinishError, LLMResponseError
from codegen.llm.telemetry import report_section, summarize_raw
from codegen.pilot import read_jsonl


class Response(io.BytesIO):
    status = 200
    headers = {}

    def __init__(self, content="answer", usage=None, finish="stop", choices=True):
        envelope = {
            "choices": [{"message": {"content": content}, "finish_reason": finish}]
            if choices
            else []
        }
        if usage is not None:
            envelope["usage"] = usage
        super().__init__(json.dumps(envelope).encode())


def usage(prompt=11, completion=7, reasoning=3):
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    }


def test_client_raw_summary_manifest_report_and_resume(tmp_path):
    with patch.dict("os.environ", groq.env(tmp_path), clear=True):
        client = LLMClient.from_env(budget=groq.budget(tmp_path, groq.Clock()))
        pilot = groq.make_pilot(tmp_path, client)
        answers = groq.fake_llm()

        def respond(request, **kwargs):
            body = json.loads(request.data)
            prompt = body["messages"][-1]["content"]
            content = (
                json.dumps(answers.chat_json.return_value)
                if client.current_step == "P5"
                else answers.chat.side_effect(prompt)
            )
            return Response(content, usage())

        with patch("urllib.request.urlopen", side_effect=respond) as transport:
            pilot.run(["P1", "P2", "P3", "P5", "P6"])
            assert transport.call_count == 21
        raw = pilot.run_dir / "raw"
        metadata = list(raw.rglob("*.meta.json"))
        assert len(metadata) == 21
        assert all(
            json.loads(path.read_text(encoding="utf-8"))["api_style"] == "openai"
            for path in metadata
        )
        summary = summarize_raw(raw)
        for step, attempts in (("P2", 3), ("P3", 9), ("P5", 9)):
            counters = summary["by_step"][step]
            assert counters["requests"] == counters["usage_responses"] == attempts
            assert counters["prompt_tokens"] == 11 * attempts
            assert (
                counters["completion_tokens"]
                == counters["output_tokens"]
                == 7 * attempts
            )
            assert (
                counters["reasoning_tokens"]
                == counters["thought_tokens"]
                == 3 * attempts
            )
            assert counters["answer_tokens"] == 4 * attempts
            assert counters["total_tokens"] == 18 * attempts
            assert counters["unknown_usage_attempts"] == 0
        totals = summary["totals"]
        assert (
            totals["prompt_tokens"],
            totals["completion_tokens"],
            totals["total_tokens"],
        ) == (231, 147, 378)
        assert totals["ledger_charged_tokens"] == 378
        assert totals["ledger_reserved_tokens"] > totals["total_tokens"]
        manifest_path = pilot.run_dir / "manifest.json"
        assert (
            json.loads(manifest_path.read_text(encoding="utf-8"))["llm_usage"]
            == summary
        )
        report = (pilot.run_dir / "report.md").read_text(encoding="utf-8")
        assert "| TOTAL | 21 | 231 | 147 | 63 | 378 |" in report
        assert "already include reasoning" in report
        assert "Reserved tokens (estimate + cap)" in report
        # Rescan artifacts; never add the previous manifest totals to them.
        with patch("urllib.request.urlopen") as transport:
            pilot.run(["P2", "P3", "P5", "P6"])
            transport.assert_not_called()
        assert summarize_raw(raw) == summary
        assert (
            json.loads(manifest_path.read_text(encoding="utf-8"))["llm_usage"]
            == summary
        )
        assert (pilot.run_dir / "report.md").read_text(encoding="utf-8").count(
            "| TOTAL | 21 | 231 | 147 | 63 | 378 |"
        ) == 1


def test_pipeline_report_includes_failed_generation_usage_and_unknown_attempt(tmp_path):
    with patch.dict("os.environ", groq.env(tmp_path), clear=True):
        client = LLMClient.from_env(
            budget=groq.budget(tmp_path, groq.Clock(), max_wait=61), json_attempts=2
        )
        pilot = groq.make_pilot(tmp_path, client)
        answers = groq.fake_llm()
        calls = {"P2": 0, "P3": 0, "P5": 0}

        def respond(request, **kwargs):
            step = client.current_step
            calls[step] += 1
            prompt = json.loads(request.data)["messages"][-1]["content"]
            if step == "P2" and calls[step] == 1:
                return Response("not an approach array", usage())
            if step == "P3" and calls[step] == 1:
                return Response("truncated code", usage(), finish="length")
            if step == "P5":
                if calls[step] == 1:
                    return Response("not JSON", usage())
                return Response(
                    json.dumps(answers.chat_json.return_value),
                    None if calls[step] == 2 else usage(),
                )
            return Response(answers.chat.side_effect(prompt), usage())

        with patch("urllib.request.urlopen", side_effect=respond):
            pilot.run(["P1", "P2", "P3", "P5", "P6"])
        assert calls == {"P2": 3, "P3": 6, "P5": 6}
        manifest_path = pilot.run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        counters = manifest["llm_usage"]["totals"]
        assert counters["total_tokens"] == 252
        assert counters["completion_tokens"] == 98
        assert counters["usage_responses"] == 14
        assert counters["unknown_usage_attempts"] == 1
        assert counters["ledger_charged_tokens"] > counters["total_tokens"]
        assert manifest["executions"][-1]["step_status"]["P2"] == "incomplete"
        assert manifest["executions"][-1]["step_status"]["P3"] == "incomplete"
        assert manifest["llm_usage"] == summarize_raw(pilot.run_dir / "raw")
        report = (pilot.run_dir / "report.md").read_text(encoding="utf-8")
        assert "252 (partial 14/15)" in report
        assert "| TOTAL | 14 | 1 | 15 |" in report
        with patch("urllib.request.urlopen") as transport:
            pilot.run(["P6"])
            transport.assert_not_called()
        assert (
            json.loads(manifest_path.read_text(encoding="utf-8"))["llm_usage"]
            == manifest["llm_usage"]
        )


def test_usage_counts_json_corrections_abnormal_finish_and_bad_envelope(tmp_path):
    client = LLMClient(
        "http://offline.test",
        api_style="openai",
        raw_output_dir=tmp_path,
        json_attempts=2,
    )
    client.current_step = "P5"
    with patch(
        "urllib.request.urlopen",
        side_effect=[
            Response("not json", usage(5, 4, 1)),
            Response('{"ok":true}', usage(6, 5, 2)),
        ],
    ):
        assert client.chat_json("prompt", schema={"type": "object"}) == {"ok": True}
    client.current_step = "P3"
    with patch(
        "urllib.request.urlopen",
        return_value=Response("partial", usage(7, 8, 3), finish="length"),
    ):
        with pytest.raises(LLMFinishError):
            client.chat("prompt")
    with patch(
        "urllib.request.urlopen",
        return_value=Response(usage=usage(10, 11, 4), choices=False),
    ):
        with pytest.raises(LLMResponseError):
            client.chat("prompt")
    summary = summarize_raw(tmp_path)
    assert summary["by_step"]["P5"]["total_tokens"] == 20
    assert summary["by_step"]["P3"]["total_tokens"] == 36
    assert summary["totals"]["total_tokens"] == 56
    assert (
        summary["totals"]["completion_tokens"] == 28
    )  # Reasoning is already included.
    assert summary["totals"]["reasoning_tokens"] == 10
    assert summary["totals"]["usage_responses"] == 4


def test_failed_http_and_unknown_usage_are_separate_from_ledger_estimates(tmp_path):
    quota = groq.budget(tmp_path, groq.Clock())
    client = LLMClient(
        "http://offline.test",
        api_style="openai",
        budget=quota,
        raw_output_dir=tmp_path / "raw",
        max_output_tokens=100,
        backoff_seconds=0,
    )
    client.current_step = "P2"
    error = urllib.error.HTTPError(
        "http://offline.test",
        503,
        "offline",
        {},
        io.BytesIO(json.dumps({"usage": usage(2, 3, 1)}).encode()),
    )
    with patch("urllib.request.urlopen", side_effect=[error, Response()]):
        assert client.chat("prompt") == "answer"
    summary = summarize_raw(tmp_path / "raw")
    data = summary["totals"]
    assert (
        data["requests"] == 2
        and data["usage_responses"] == data["unknown_usage_attempts"] == 1
    )
    assert (data["prompt_tokens"], data["completion_tokens"], data["total_tokens"]) == (
        2,
        3,
        5,
    )
    assert data["token_responses"]["total_tokens"] == 1
    assert data["ledger_charged_tokens"] == data["ledger_reserved_tokens"] > 5
    report = report_section({"llm_usage": summary})
    assert "5 (partial 1/2)" in report
    assert "| TOTAL | 1 | 1 | 2 |" in report


@pytest.mark.parametrize(
    "reported",
    [None, {}, {"prompt_tokens": True, "completion_tokens": -1, "total_tokens": "10"}],
)
def test_unknown_counters_stay_unknown_in_summary_and_report(tmp_path, reported):
    client = LLMClient(
        "http://offline.test", api_style="openai", raw_output_dir=tmp_path
    )
    with patch("urllib.request.urlopen", return_value=Response(usage=reported)):
        client.chat("prompt")
    summary = summarize_raw(tmp_path)
    assert summary["totals"]["total_tokens"] is None
    assert summary["totals"]["completion_tokens"] is None
    assert summary["totals"]["unknown_usage_attempts"] == 1
    assert "| TOTAL | 1 | N/A | N/A | N/A | N/A |" in report_section(
        {"llm_usage": summary}
    )


def test_legacy_raw_partial_usage_and_reasoning_precedence(tmp_path):
    client = LLMClient(
        "http://offline.test", api_style="openai", raw_output_dir=tmp_path
    )
    reported = {
        "completion_tokens": 8,
        "reasoning_tokens": 6,
        "completion_tokens_details": {"reasoning_tokens": 3},
    }
    with patch("urllib.request.urlopen", return_value=Response(usage=reported)):
        client.chat("prompt")
    # The original PR's raw artifacts lack api_style; a parsed sidecar is not a second response.
    metadata = next(tmp_path.glob("*.meta.json"))
    data = json.loads(metadata.read_text(encoding="utf-8"))
    data.pop("api_style")
    metadata.write_text(json.dumps(data), encoding="utf-8")
    metadata.with_name(metadata.name.replace(".meta.json", ".parsed.json")).write_text(
        json.dumps({"usage": reported}), encoding="utf-8"
    )
    totals = summarize_raw(tmp_path)["totals"]
    assert totals["requests"] == 1
    assert totals["completion_tokens"] == 8
    assert totals["reasoning_tokens"] == 3
    assert totals["answer_tokens"] == 5
    assert totals["prompt_tokens"] is totals["total_tokens"] is None


@pytest.mark.parametrize(
    "details,top,expected",
    [
        (None, None, None),
        (None, 2, 2),
        ({"reasoning_tokens": 0}, 2, 0),
        ({"reasoning_tokens": True}, 2, 2),
    ],
)
def test_reasoning_unknown_zero_and_provider_fallback(tmp_path, details, top, expected):
    client = LLMClient(
        "http://offline.test", api_style="openai", raw_output_dir=tmp_path
    )
    reported = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    if details is not None:
        reported["completion_tokens_details"] = details
    if top is not None:
        reported["reasoning_tokens"] = top
    with patch("urllib.request.urlopen", return_value=Response(usage=reported)):
        client.chat("prompt")
    counters = summarize_raw(tmp_path)["totals"]
    assert counters["reasoning_tokens"] == expected
    assert counters["completion_tokens"] == 7 and counters["total_tokens"] == 18
    assert counters["answer_tokens"] == (None if expected is None else 7 - expected)


def test_invalid_response_json_remains_unknown(tmp_path):
    class BrokenResponse(io.BytesIO):
        status = 200
        headers = {}

    client = LLMClient(
        "http://offline.test", api_style="openai", raw_output_dir=tmp_path
    )
    with patch("urllib.request.urlopen", return_value=BrokenResponse(b"not JSON")):
        with pytest.raises(LLMResponseError):
            client.chat("prompt")
    totals = summarize_raw(tmp_path)["totals"]
    assert totals["unknown_usage_attempts"] == 1
    assert totals["total_tokens"] is None


def test_export_preserves_first_approach_index_when_a1_fails(tmp_path):
    pilot = groq.make_pilot(tmp_path, groq.fake_llm())
    with patch.dict("os.environ", groq.env(tmp_path), clear=True):
        pilot.run(["P1", "P2", "P3"])
        p2 = pilot.load("P2")
        pid = p2[0]["problem_id"]
        p2[0].update(json_valid=False, parse_error="synthetic A1 failure")
        # A duplicate gets its first index; it still occupies its P2 line position.
        p2.insert(1, dict(p2[0]))
        codes = [
            row
            for row in pilot.load("P3")
            if not (row["problem_id"] == pid and row["approach_id"] == "A1")
        ]
        pilot._write_codes_export(p2, codes)
    exported = read_jsonl(pilot.run_dir / "codes_export.jsonl")
    rows = [row for row in exported if row["problem_id"] == pid]
    assert [(r["approach_id"], r["approach_index"]) for r in rows] == [
        ("A2", 2),
        ("A3", 3),
    ]
    expected = {
        "problem_id",
        "approach_index",
        "approach_id",
        "language",
        "source",
        "source_sha256",
        "model_id",
        "revision",
        "serving_mode",
        "prompt_version",
        "dataset_id",
        "dataset_revision",
        "run_id",
        "created_at",
    }
    assert all(set(row) == expected for row in exported)
    # In ordinary three-approach data, a missing A1 leaves index 1 for A2, never 0.
    pilot._write_codes_export(p2[:1] + p2[2:], codes)
    assert read_jsonl(pilot.run_dir / "codes_export.jsonl")[0]["approach_index"] == 1
