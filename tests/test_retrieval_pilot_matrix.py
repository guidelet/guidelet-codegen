"""Pilot integration tests for R1 × H1 matrix and baseline prompt_version invariant."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any

import pytest

from codegen.judge.http_client import JudgeResult
from codegen.languages import resolve_language
from codegen.pilot import Pilot, PilotOptions, format_prompt_version

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = REPO_ROOT / "codegen" / "prompts"

_HAS_GROUNDING_PORT = importlib.util.find_spec("codegen.grounding") is not None
_PILOT_OPTION_NAMES = {f.name for f in dataclass_fields(PilotOptions)}
_HAS_R1_H1_HOOKS = _HAS_GROUNDING_PORT and any(
    name in _PILOT_OPTION_NAMES
    for name in ("retrieval_provider", "reference_provider", "references_path")
)


class _FakeLLM:
    def __init__(self, *, language: str = "cpp17") -> None:
        self.raw_output_dir: Path = Path(".")
        self.current_step: str = ""
        self.language = language
        self.prompts: list[tuple[str, str]] = []

    def chat(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0,
        seed: int | None = None,
    ) -> str:
        self.prompts.append((self.current_step, prompt))
        if self.current_step == "P2":
            return json.dumps(
                [
                    {
                        "name": "Direct Simulation",
                        "ideaSummary": "Simulate directly with a single linear scan.",
                        "timeTypical": "O(n)",
                        "spaceTypical": "O(1)",
                        "expectsFullPass": True,
                        "prerequisiteLevel": "L1",
                        "requiredConcepts": ["implementation"],
                        "unmappedConcepts": [],
                    }
                ]
            )
        if self.language == "cpp17":
            return "```cpp\n#include <iostream>\nint main() { std::cout << 1 << '\\n'; }\n```"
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
        return {
            "inferredIdeaSummary": "Linear scan",
            "inferredTime": "O(n)",
            "inferredSpace": "O(1)",
            "requiredConcepts": ["implementation"],
            "unmappedConcepts": [],
            "prerequisiteLevel": "L1",
        }


class _FakeJudge:
    def evaluate(
        self,
        source: str,
        language: str,
        tests: Any,
        time_limit_ms: int,
        memory_limit_mb: int,
    ) -> JudgeResult:
        return JudgeResult(
            verdict="AC",
            passed=len(tests),
            total=len(tests),
            runtime_ms=10.0,
            memory_kb=1024,
            error=None,
            raw={"verdict": "AC"},
        )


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


@pytest.mark.skipif(
    not _HAS_R1_H1_HOOKS,
    reason="Pending Lane A merge (codegen.grounding port + Pilot R1/H1 hooks)",
)
@pytest.mark.parametrize("r1_enabled", [False, True])
@pytest.mark.parametrize("h1_mode", ["off", "verdict_only", "failing_test"])
def test_r1_x_h1_pilot_matrix(
    r1_enabled: bool,
    h1_mode: str,
    tmp_path: Path,
) -> None:
    """Full {R1 on/off} x {H1 off / verdict_only / failing_test} matrix via Pilot.

    This test activates automatically once Lane A merges ``codegen.grounding``
    and Pilot R1/H1 hooks and this branch is rebased onto ``main``.
    """
    raise AssertionError(
        f"Unwired Lane A hooks for r1_enabled={r1_enabled}, h1_mode={h1_mode} in {tmp_path}"
    )
