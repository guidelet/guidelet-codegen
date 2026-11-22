"""Offline tests for R1 grounding port, registry, and byte-identical baseline prompts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock, patch

from pydantic import ValidationError

from codegen.grounding import (
    REFERENCE_PROVIDER_REGISTRY,
    GroundingConfigError,
    NullReferenceProvider,
    ReferenceProvider,
    ReferenceSolution,
    format_references_for_prompt,
    is_grounding_enabled,
    register_reference_provider,
    resolve_reference_provider,
)
from codegen.pilot import Pilot, PilotOptions, format_prompt_version, main, read_jsonl
from config.settings import REPO_ROOT
from tests.test_baseline import SAMPLE_APPROACHES, _write_snapshot

# Frozen snapshot of baseline prompt_version identifiers at main@dd37ac1.
BASELINE_PROMPT_VERSIONS_DD37AC1: dict[str, str] = {
    "p2_approaches": "p2_approaches@883111cdf66c",
    "p3_code": "p3_code@cf95f290e23a",
    "p3_code_cpp17": "p3_code_cpp17@af9574c43a18",
    "p5_fidelity": "p5_fidelity@7735513547e0",
    "p5_fidelity_cpp17": "p5_fidelity_cpp17@f1021ec952c0",
}

EXPECTED_EXPORT_KEYS: frozenset[str] = frozenset(
    {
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
)


class FakeReferenceProvider:
    """In-memory ``ReferenceProvider`` implementation for offline R1 tests."""

    provider_id: str = "fake-jsonl"

    def __init__(self, solutions: list[ReferenceSolution] | None = None) -> None:
        self._solutions = solutions or [
            ReferenceSolution(
                problem_id="200/B",
                source="openr1",
                source_submission_id="sub-200-1",
                language="cpp17",
                code="int main() { return 0; }\n",
                quality_tier="gold",
            ),
            ReferenceSolution(
                problem_id="200/B",
                source="openr1",
                source_submission_id="sub-200-2",
                language="cpp17",
                code="int main() { return 0; }\n",
                quality_tier=None,
            ),
        ]

    def references(self, problem_id: str, limit: int) -> list[ReferenceSolution]:
        matching = [item for item in self._solutions if item.problem_id == problem_id]
        if not matching:
            matching = [
                ReferenceSolution(
                    problem_id=problem_id,
                    source="openr1",
                    source_submission_id=f"sub-{problem_id.replace('/', '_')}-1",
                    language="cpp17",
                    code="int main() { return 0; }\n",
                    quality_tier="silver",
                )
            ]
        return matching[:limit]


class GroundingPortTests(unittest.TestCase):
    _STRIPPED_ENV_KEYS = frozenset(
        {
            "JUDGE_URL",
            "JUDGE_API_KEY",
            "JUDGE_HOST",
            "GOOGLE_API_KEY",
            "GROQ_API_KEY",
            "LLM_API_KEY_ENV",
            "LLM_PROVIDER",
            "LLM_BUDGET_PATH",
            "LLM_URL",
            "LLM_API_STYLE",
            "LLM_MODEL",
            "LLM_JSON_MODE",
            "LLM_JSON_SCHEMA_STRIP",
            "OLLAMA_URL",
            "OLLAMA_API_STYLE",
            "OLLAMA_MODEL",
        }
    )

    @classmethod
    def _clean_env(cls, **overrides: str) -> dict[str, str]:
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in cls._STRIPPED_ENV_KEYS
        }
        env.update(overrides)
        return env

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.snapshot_dir = self.root / "snapshot"
        _write_snapshot(self.snapshot_dir, selection_ids=["200/B"])
        self.llm = Mock()
        self.llm.chat.side_effect = self._mock_llm_chat

    @staticmethod
    def _mock_llm_chat(prompt: str, *args: object) -> str:
        if "JSON ARRAY" in prompt:
            return json.dumps(SAMPLE_APPROACHES)
        if "C++17" in prompt:
            return "```cpp\n#include <iostream>\nint main() { return 0; }\n```"
        return "```python\nprint(1)\n```"

    def test_reference_solution_pydantic_validation(self) -> None:
        sol = ReferenceSolution(
            problem_id="1263/C",
            source="codeforces",
            source_submission_id="cf-99",
            language="cpp17",
            code="int main() {}",
            quality_tier="tier-1",
        )
        self.assertEqual(sol.problem_id, "1263/C")
        self.assertEqual(sol.quality_tier, "tier-1")

        sol_none = ReferenceSolution(
            problem_id="1263/C",
            source="codeforces",
            source_submission_id="cf-100",
            language="python3",
            code="print(1)",
            quality_tier=None,
        )
        self.assertIsNone(sol_none.quality_tier)

        for bad_kwargs in (
            {"problem_id": "   "},
            {"source": ""},
            {"source_submission_id": "  "},
            {"language": ""},
            {"code": "   "},
            {"quality_tier": "   "},
            {"unexpected_field": "x"},
        ):
            with (
                self.subTest(bad_kwargs=bad_kwargs),
                self.assertRaises(ValidationError),
            ):
                payload: dict[str, object] = {
                    "problem_id": "1263/C",
                    "source": "cf",
                    "source_submission_id": "1",
                    "language": "cpp17",
                    "code": "int main(){}",
                    **bad_kwargs,
                }
                ReferenceSolution.model_validate(payload)

    def test_null_provider_and_registry_contracts(self) -> None:
        null_provider = NullReferenceProvider()
        self.assertIsInstance(null_provider, ReferenceProvider)
        self.assertEqual(null_provider.provider_id, "null")
        self.assertEqual(null_provider.references("200/B", 5), [])
        self.assertFalse(is_grounding_enabled(null_provider, 5))
        self.assertFalse(is_grounding_enabled(FakeReferenceProvider(), 0))
        self.assertTrue(is_grounding_enabled(FakeReferenceProvider(), 2))

        with self.assertRaises(GroundingConfigError):
            null_provider.references("200/B", -1)
        with self.assertRaises(GroundingConfigError):
            is_grounding_enabled(null_provider, -1)

        resolved_null = resolve_reference_provider("null")
        self.assertEqual(resolved_null.provider_id, "null")

        with self.assertRaises(GroundingConfigError) as ctx:
            resolve_reference_provider("jsonl", path=self.root / "refs.jsonl")
        self.assertIn("jsonl", str(ctx.exception))

        # Test dynamic registration for lane B and cleanup.
        register_reference_provider(
            "temp_jsonl", lambda **_: FakeReferenceProvider(), overwrite=True
        )
        self.addCleanup(REFERENCE_PROVIDER_REGISTRY.pop, "temp_jsonl", None)
        resolved = resolve_reference_provider("temp_jsonl")
        self.assertEqual(resolved.provider_id, "fake-jsonl")

    def test_baseline_prompts_and_prompt_versions_match_dd37ac1_byte_for_byte(
        self,
    ) -> None:
        prompts_root = REPO_ROOT / "codegen/prompts"
        for name, expected_pv in BASELINE_PROMPT_VERSIONS_DD37AC1.items():
            content = (prompts_root / f"{name}.txt").read_text(encoding="utf-8")
            self.assertEqual(format_prompt_version(name, content), expected_pv)

        # Verify Pilot with NullReferenceProvider (and with non-null provider but N=0)
        # produces identical prompt bytes and prompt_versions to main@dd37ac1.
        for label, provider, n_refs in (
            ("default_null", None, 0),
            ("explicit_null_n3", NullReferenceProvider(), 3),
            ("fake_provider_n0", FakeReferenceProvider(), 0),
        ):
            with self.subTest(case=label):
                self.llm.reset_mock()
                run_dir = self.root / f"run_{label}"
                pilot = Pilot(
                    self.snapshot_dir,
                    run_dir,
                    PilotOptions(
                        approaches=3,
                        problem_source="eval-snapshot",
                        eval_snapshot_dir=str(self.snapshot_dir),
                        language="cpp17",
                        references_n=n_refs,
                    ),
                    llm=self.llm,
                    reference_provider=provider,
                    clock=lambda: datetime(2026, 11, 19, 8, 0, tzinfo=UTC),
                )
                self.assertEqual(
                    pilot.prompt_versions(),
                    {
                        "P2": BASELINE_PROMPT_VERSIONS_DD37AC1["p2_approaches"],
                        "P3": BASELINE_PROMPT_VERSIONS_DD37AC1["p3_code_cpp17"],
                        "P5": BASELINE_PROMPT_VERSIONS_DD37AC1["p5_fidelity_cpp17"],
                    },
                )
                with patch.dict(
                    "os.environ",
                    self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it"),
                    clear=True,
                ):
                    pilot.run(["P1", "P2", "P3"])

                problems = pilot.load("P1")
                expected_p2_prompt = (
                    (prompts_root / "p2_approaches.txt")
                    .read_text(encoding="utf-8")
                    .replace("$K", "3")
                    .replace("$PROBLEM", Pilot.problem_text(problems[0]))
                    .replace(
                        "$SCHEMA",
                        json.dumps(
                            {
                                **pilot.schemas["approach"],
                                "minItems": 3,
                                "maxItems": 3,
                            }
                        ),
                    )
                    .replace(
                        "$CONCEPTS",
                        json.dumps(pilot.catalog.prompt_rows(), ensure_ascii=False),
                    )
                )
                actual_p2_prompt = self.llm.chat.call_args_list[0].args[0]
                self.assertEqual(
                    actual_p2_prompt.encode("utf-8"),
                    expected_p2_prompt.encode("utf-8"),
                )

                expected_p3_prompt = (
                    (prompts_root / "p3_code_cpp17.txt")
                    .read_text(encoding="utf-8")
                    .replace("$PROBLEM", Pilot.problem_text(problems[0]))
                    .replace(
                        "$APPROACH",
                        json.dumps(SAMPLE_APPROACHES[0], ensure_ascii=False),
                    )
                )
                actual_p3_prompt = self.llm.chat.call_args_list[1].args[0]
                self.assertEqual(
                    actual_p3_prompt.encode("utf-8"),
                    expected_p3_prompt.encode("utf-8"),
                )

                for row in pilot.load("P2"):
                    self.assertNotIn("reference_provider", row)
                    self.assertNotIn("reference_ids", row)
                for row in pilot.load("P3"):
                    self.assertNotIn("reference_provider", row)
                    self.assertNotIn("reference_ids", row)

    def test_grounding_enabled_uses_grounded_templates_and_records_provenance(
        self,
    ) -> None:
        custom_prompts = self.root / "prompts"
        shutil.copytree(REPO_ROOT / "codegen/prompts", custom_prompts)
        p2_grounded_text = (custom_prompts / "p2_approaches.txt").read_text(
            encoding="utf-8"
        ) + "\nRefs:\n$REFERENCES\n"
        p3_grounded_text = (custom_prompts / "p3_code_cpp17.txt").read_text(
            encoding="utf-8"
        ) + "\nRefs:\n$REFERENCES\n"
        (custom_prompts / "p2_approaches_grounded.txt").write_text(
            p2_grounded_text, encoding="utf-8", newline="\n"
        )
        (custom_prompts / "p3_code_cpp17_grounded.txt").write_text(
            p3_grounded_text, encoding="utf-8", newline="\n"
        )

        provider = FakeReferenceProvider()
        run_dir = self.root / "run_grounded"
        pilot = Pilot(
            self.snapshot_dir,
            run_dir,
            PilotOptions(
                approaches=3,
                problem_source="eval-snapshot",
                eval_snapshot_dir=str(self.snapshot_dir),
                language="cpp17",
                references_n=2,
            ),
            llm=self.llm,
            prompts_dir=custom_prompts,
            reference_provider=provider,
            clock=lambda: datetime(2026, 11, 19, 8, 0, tzinfo=UTC),
        )
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it"),
            clear=True,
        ):
            pilot.run(["P1", "P2", "P3"])

        expected_p2_pv = (
            "p2_approaches_grounded@"
            + hashlib.sha256(p2_grounded_text.encode("utf-8")).hexdigest()[:12]
        )
        expected_p3_pv = (
            "p3_code_cpp17_grounded@"
            + hashlib.sha256(p3_grounded_text.encode("utf-8")).hexdigest()[:12]
        )
        self.assertEqual(pilot.prompt_versions()["P2"], expected_p2_pv)
        self.assertEqual(pilot.prompt_versions()["P3"], expected_p3_pv)

        expected_refs_str = format_references_for_prompt(
            provider.references("200/B", 2)
        )
        for call in self.llm.chat.call_args_list:
            self.assertIn(expected_refs_str, call.args[0])

        for row in pilot.load("P2"):
            self.assertEqual(row["reference_provider"], "fake-jsonl")
            self.assertEqual(row["reference_ids"], ["sub-200-1", "sub-200-2"])
            self.assertEqual(row["prompt_version"], expected_p2_pv)

        for row in pilot.load("P3"):
            self.assertEqual(row["reference_provider"], "fake-jsonl")
            self.assertEqual(row["reference_ids"], ["sub-200-1", "sub-200-2"])
            self.assertEqual(row["prompt_version"], expected_p3_pv)

        exported = read_jsonl(run_dir / "codes_export.jsonl")
        self.assertEqual(len(exported), 3)
        for row in exported:
            self.assertEqual(set(row.keys()), EXPECTED_EXPORT_KEYS)
            self.assertEqual(row["prompt_version"], expected_p3_pv)

    def test_missing_grounded_template_raises_grounding_config_error(self) -> None:
        custom_prompts = self.root / "prompts_missing_grounded"
        shutil.copytree(REPO_ROOT / "codegen/prompts", custom_prompts)
        for path in custom_prompts.glob("*_grounded.txt"):
            path.unlink()

        with self.assertRaises(GroundingConfigError) as ctx:
            Pilot(
                self.snapshot_dir,
                self.root / "run_missing_grounded",
                PilotOptions(
                    approaches=1,
                    problem_source="eval-snapshot",
                    eval_snapshot_dir=str(self.snapshot_dir),
                    language="cpp17",
                    references_n=2,
                ),
                llm=self.llm,
                prompts_dir=custom_prompts,
                reference_provider=FakeReferenceProvider(),
            )
        self.assertIn("_grounded.txt", str(ctx.exception))

    def test_jsonl_provider_resolution_passes_language(self) -> None:
        captured: dict[str, object] = {}

        def fake_factory(**kwargs: object) -> ReferenceProvider:
            captured.update(kwargs)
            return FakeReferenceProvider()

        register_reference_provider("jsonl", fake_factory, overwrite=True)
        self.addCleanup(REFERENCE_PROVIDER_REGISTRY.pop, "jsonl", None)
        refs_file = self.root / "refs.jsonl"
        refs_file.write_text("{}\n", encoding="utf-8")

        custom_prompts = self.root / "prompts_with_grounded"
        shutil.copytree(REPO_ROOT / "codegen/prompts", custom_prompts)
        (custom_prompts / "p2_approaches_grounded.txt").write_text(
            "P2 $REFERENCES\n", encoding="utf-8"
        )
        (custom_prompts / "p3_code_cpp17_grounded.txt").write_text(
            "P3 C++17 $REFERENCES\n", encoding="utf-8"
        )

        Pilot(
            self.snapshot_dir,
            self.root / "run_jsonl_lang",
            PilotOptions(
                approaches=1,
                problem_source="eval-snapshot",
                eval_snapshot_dir=str(self.snapshot_dir),
                language="cpp17",
                references_file=str(refs_file),
                references_n=2,
            ),
            llm=self.llm,
            prompts_dir=custom_prompts,
        )
        self.assertEqual(captured["language"], "cpp17")
        self.assertEqual(captured["limit"], 2)
        self.assertEqual(captured["path"], refs_file.resolve())

    def test_unregistered_reference_provider_fails_clearly(self) -> None:
        with self.assertRaises(GroundingConfigError) as ctx:
            resolve_reference_provider("unregistered_jsonl", path=self.root / "r.jsonl")
        self.assertIn("unregistered_jsonl", str(ctx.exception))

    def test_cli_main_registers_jsonl_provider_and_records_manifest(self) -> None:
        previous = REFERENCE_PROVIDER_REGISTRY.get("jsonl")
        self.addCleanup(
            lambda: (
                REFERENCE_PROVIDER_REGISTRY.__setitem__("jsonl", previous)
                if previous is not None
                else REFERENCE_PROVIDER_REGISTRY.pop("jsonl", None)
            )
        )
        REFERENCE_PROVIDER_REGISTRY.pop("jsonl", None)

        fixtures_dir = REPO_ROOT / "tests" / "fixtures"
        refs_jsonl = self.root / "references_sample.jsonl"
        refs_manifest = self.root / "references_sample.manifest.json"
        refs_jsonl.write_bytes(
            (fixtures_dir / "references_sample.jsonl")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        )
        refs_manifest.write_bytes(
            (fixtures_dir / "references_sample.manifest.json")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        )
        _write_snapshot(
            self.snapshot_dir,
            problems=[
                {
                    "id": "9000/A",
                    "contest_id": "9000",
                    "contest_start": 1700000000,
                    "rating": 1400,
                    "statement": "Problem 9000/A\n",
                    "time_limit": 1.0,
                    "memory_limit": 256,
                    "tests": [{"input": "1\n", "output": "1\n"}],
                }
            ],
            selection_ids=["9000/A"],
        )

        fake_llm = Mock()
        fake_llm.raw_output_dir = self.root / "raw"
        fake_llm.current_step = ""
        fake_llm.chat.side_effect = lambda prompt, *a, **kw: (
            json.dumps([SAMPLE_APPROACHES[0]])
            if "JSON ARRAY" in prompt
            else "```cpp\nint main() { return 0; }\n```"
        )
        run_dir = self.root / "run_cli_jsonl_refs"

        with (
            patch("codegen.pilot.load_dotenv"),
            patch.dict(
                "os.environ",
                self._clean_env(
                    LLM_API_STYLE="gemini",
                    LLM_MODEL="gemma-4-31b-it",
                    GOOGLE_API_KEY="fake-key",
                ),
                clear=True,
            ),
            patch("codegen.pilot.LLMClient.from_env", return_value=fake_llm),
        ):
            code = main(
                [
                    "--problem-source",
                    "eval-snapshot",
                    "--eval-snapshot-dir",
                    str(self.snapshot_dir),
                    "--language",
                    "cpp17",
                    "--approaches",
                    "1",
                    "--judge-mode",
                    "mock",
                    "--references-file",
                    str(refs_jsonl),
                    "--references-n",
                    "2",
                    "--steps",
                    "P1,P2,P3",
                    "--run-dir",
                    str(run_dir),
                ]
            )

        self.assertEqual(code, 0)
        self.assertIn("jsonl", REFERENCE_PROVIDER_REGISTRY)
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["reference_provider"], "jsonl")
        self.assertEqual(manifest["references_n"], 2)
        p2_rows = read_jsonl(run_dir / "approaches.jsonl")
        p3_rows = read_jsonl(run_dir / "codes.jsonl")
        self.assertEqual(p2_rows[0]["reference_provider"], "jsonl")
        self.assertEqual(p2_rows[0]["reference_ids"], ["sub_003", "sub_001"])
        self.assertEqual(p3_rows[0]["reference_provider"], "jsonl")
        self.assertEqual(p3_rows[0]["reference_ids"], ["sub_003", "sub_001"])


if __name__ == "__main__":
    unittest.main()
