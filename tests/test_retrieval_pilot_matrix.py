"""End-to-end offline Pilot matrix tests for {R1 on/off} x {H1 off / verdict_only / failing_test}."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from codegen.grounding import REFERENCE_PROVIDER_REGISTRY
from codegen.judge.http_client import CaseResult, JudgeResult, JudgeTest, summarize
from codegen.languages import resolve_language
from codegen.pilot import Pilot, PilotOptions, format_prompt_version, read_jsonl
from codegen.retrieval import PROVIDER_NAME, register_jsonl_provider
from tests.test_baseline import SAMPLE_APPROACHES, _write_snapshot
from tests.test_grounding_port import BASELINE_PROMPT_VERSIONS_DD37AC1

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = REPO_ROOT / "codegen" / "prompts"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SAMPLE_JSONL = FIXTURES_DIR / "references_sample.jsonl"
SAMPLE_MANIFEST = FIXTURES_DIR / "references_sample.manifest.json"


@pytest.fixture()
def sample_jsonl(tmp_path: Path) -> Path:
    """Copy committed fixture with LF line endings so SHA-256 matches on Windows and Linux."""
    dest_jsonl = tmp_path / SAMPLE_JSONL.name
    dest_jsonl.write_bytes(SAMPLE_JSONL.read_bytes().replace(b"\r\n", b"\n"))
    dest_manifest = tmp_path / SAMPLE_MANIFEST.name
    dest_manifest.write_bytes(SAMPLE_MANIFEST.read_bytes().replace(b"\r\n", b"\n"))
    return dest_jsonl


@pytest.fixture()
def registered_jsonl_provider() -> Iterator[None]:
    previous = REFERENCE_PROVIDER_REGISTRY.get(PROVIDER_NAME)
    register_jsonl_provider(overwrite=True)
    try:
        yield
    finally:
        if previous is None:
            REFERENCE_PROVIDER_REGISTRY.pop(PROVIDER_NAME, None)
        else:
            REFERENCE_PROVIDER_REGISTRY[PROVIDER_NAME] = previous


class _FakeLLM:
    def __init__(self, *, language: str = "cpp17") -> None:
        self.raw_output_dir: Path = Path(".")
        self.current_step: str = ""
        self.language = language
        self.prompts: list[tuple[str, str]] = []
        self._ph_calls = 0

    def chat(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0,
        seed: int | None = None,
    ) -> str:
        self.prompts.append((self.current_step, prompt))
        if self.current_step == "P2":
            return json.dumps(SAMPLE_APPROACHES[:1])
        if self.current_step == "PH":
            self._ph_calls += 1
            return (
                "```cpp\n// fixed-round\n#include <iostream>\n"
                "int main() { std::cout << 42 << '\\n'; }\n```"
            )
        if self.language == "cpp17":
            return (
                "```cpp\n// initial-round\n#include <iostream>\n"
                "int main() { std::cout << 0 << '\\n'; }\n```"
            )
        return "```python\nprint(1)\n```"

    def chat_json(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0,
        seed: int | None = None,
        *,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        self.prompts.append((self.current_step, prompt))
        approach = SAMPLE_APPROACHES[0]
        return {
            "inferredIdeaSummary": approach["ideaSummary"],
            "inferredTime": approach["timeTypical"],
            "inferredSpace": approach["spaceTypical"],
            "requiredConcepts": list(approach["requiredConcepts"]),
            "unmappedConcepts": list(approach["unmappedConcepts"]),
            "prerequisiteLevel": approach["prerequisiteLevel"],
        }


class _FakeJudge:
    """Returns WA on initial code and AC on repaired code."""

    def evaluate(
        self,
        source: str,
        language: str,
        tests: Sequence[JudgeTest | Mapping[str, str]],
        time_limit_ms: int,
        memory_limit_mb: int,
    ) -> JudgeResult:
        if "fixed-round" in source:
            cases = [
                CaseResult(
                    id=str(idx),
                    verdict="AC",
                    stdout="42\n",
                    stderr="",
                    elapsed_ms=5.0,
                )
                for idx, _ in enumerate(tests, start=1)
            ]
            return summarize(cases)
        cases = [
            CaseResult(
                id="1",
                verdict="WA",
                stdout="WRONG_OUT_0\n",
                stderr="",
                elapsed_ms=5.0,
            )
        ]
        return summarize(cases)


@pytest.mark.parametrize("language", ["python3", "cpp17"])
def test_r1_off_prompt_version_matches_baseline(
    language: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When R1 is disabled, Pilot prompt_version must remain identical to baseline."""
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setenv("LLM_API_STYLE", "openai")
    monkeypatch.setenv("LLM_URL", "http://127.0.0.1:9999")

    run_dir = tmp_path / f"run-baseline-{language}"
    options = PilotOptions(
        problems=1,
        approaches=1,
        language=language,
        judge_mode="mock",
    )
    pilot = Pilot(
        tmp_path,
        run_dir,
        options,
        llm=_FakeLLM(language=language),
        judge=_FakeJudge(),
    )

    spec = resolve_language(language)
    expected = {
        step: format_prompt_version(
            name, (PROMPTS_DIR / filename).read_text(encoding="utf-8")
        )
        for step, (name, filename) in spec.prompt_templates().items()
    }
    assert pilot.prompt_versions() == expected
    if language == "cpp17":
        assert expected["P2"] == BASELINE_PROMPT_VERSIONS_DD37AC1["p2_approaches"]
        assert expected["P3"] == BASELINE_PROMPT_VERSIONS_DD37AC1["p3_code_cpp17"]
        assert expected["P5"] == BASELINE_PROMPT_VERSIONS_DD37AC1["p5_fidelity_cpp17"]


@pytest.mark.parametrize("r1_enabled", [False, True])
@pytest.mark.parametrize("h1_mode", ["off", "verdict_only", "failing_test"])
def test_r1_x_h1_pilot_matrix(
    r1_enabled: bool,
    h1_mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registered_jsonl_provider: None,
    sample_jsonl: Path,
) -> None:
    """Run full {R1 on/off} x {H1 off / verdict_only / failing_test} matrix via Pilot."""
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setenv("LLM_API_STYLE", "openai")
    monkeypatch.setenv("LLM_URL", "http://127.0.0.1:9999")

    snapshot_dir = tmp_path / "snapshot"
    _write_snapshot(
        snapshot_dir,
        problems=[
            {
                "id": "9000/A",
                "contest_id": "9000",
                "contest_start": 1700000000,
                "rating": 1400,
                "statement": "Given n <= 100, output 42.\n",
                "time_limit": 1.0,
                "memory_limit": 256,
                "tests": [
                    {"input": "SECRET_INPUT_777\n", "output": "EXPECTED_42\n"},
                ],
            }
        ],
        selection_ids=["9000/A"],
    )

    run_dir = tmp_path / f"run-r1_{int(r1_enabled)}-h1_{h1_mode}"
    llm = _FakeLLM(language="cpp17")
    judge = _FakeJudge()

    options = PilotOptions(
        problem_source="eval-snapshot",
        eval_snapshot_dir=str(snapshot_dir),
        language="cpp17",
        approaches=1,
        judge_mode="mock",
        references_file=str(sample_jsonl) if r1_enabled else None,
        references_n=2 if r1_enabled else 0,
        harness=(h1_mode != "off"),
        harness_rounds=2,
        harness_feedback=None if h1_mode == "off" else h1_mode,
    )
    pilot = Pilot(
        tmp_path,
        run_dir,
        options,
        llm=llm,
        judge=judge,
        clock=lambda: datetime(2026, 11, 19, tzinfo=UTC),
    )

    steps = (
        ["P1", "P2", "P3", "P4", "P5", "P6"]
        if h1_mode == "off"
        else ["P1", "P2", "P3", "PH", "P5", "P6"]
    )
    pilot.run(steps)

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    p2_rows = read_jsonl(run_dir / "approaches.jsonl")
    p3_rows = read_jsonl(run_dir / "codes.jsonl")
    assert len(p2_rows) == 1
    assert len(p3_rows) == 1

    # Verify R1 invariants.
    if not r1_enabled:
        assert (
            manifest["prompt_version"]["P2"]
            == (BASELINE_PROMPT_VERSIONS_DD37AC1["p2_approaches"])
        )
        assert (
            manifest["prompt_version"]["P3"]
            == (BASELINE_PROMPT_VERSIONS_DD37AC1["p3_code_cpp17"])
        )
        assert "reference_provider" not in manifest
        assert "reference_ids" not in p2_rows[0]
        assert "reference_ids" not in p3_rows[0]
    else:
        assert manifest["prompt_version"]["P2"].startswith("p2_approaches_grounded@")
        assert manifest["prompt_version"]["P3"].startswith("p3_code_cpp17_grounded@")
        assert manifest["reference_provider"] == "jsonl"
        assert manifest["references_n"] == 2
        assert p2_rows[0]["reference_provider"] == "jsonl"
        assert p2_rows[0]["reference_ids"] == ["sub_003", "sub_001"]
        assert p3_rows[0]["reference_provider"] == "jsonl"
        assert p3_rows[0]["reference_ids"] == ["sub_003", "sub_001"]

        p2_prompts = [text for step, text in llm.prompts if step == "P2"]
        p3_prompts = [text for step, text in llm.prompts if step == "P3"]
        assert p2_prompts and "sub_003" in p2_prompts[0] and "sub_001" in p2_prompts[0]
        assert p3_prompts and "sub_003" in p3_prompts[0] and "sub_001" in p3_prompts[0]

    # Verify H1 invariants.
    harness_path = run_dir / "harness.jsonl"
    if h1_mode == "off":
        assert not harness_path.exists()
        assert (run_dir / "judge_results.jsonl").exists()
    else:
        assert harness_path.exists()
        harness_rows = read_jsonl(harness_path)
        assert [row["round"] for row in harness_rows] == [0, 1]
        assert [row["verdict"] for row in harness_rows] == ["WA", "AC"]
        assert all(row["feedback_mode"] == h1_mode for row in harness_rows)

        ph_prompts = [text for step, text in llm.prompts if step == "PH"]
        assert len(ph_prompts) == 1
        if h1_mode == "verdict_only":
            assert "SECRET_INPUT_777" not in ph_prompts[0]
            assert "EXPECTED_42" not in ph_prompts[0]
        else:
            assert "SECRET_INPUT_777" in ph_prompts[0]
            assert "EXPECTED_42" in ph_prompts[0]
            assert "WRONG_OUT_0" in ph_prompts[0]
