"""Tests for eval-snapshot problem source, C++17 language support, and codes_export.jsonl."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock, patch

from codegen.judge.http_client import CaseResult, HTTPJudgeClient, JudgeTest, summarize
from codegen.languages import (
    LANGUAGE_REGISTRY,
    extract_cpp_code,
    resolve_language,
)
from codegen.pilot import (
    PROVENANCE_FIELDS,
    Pilot,
    PilotOptions,
    main,
    read_jsonl,
    write_jsonl,
)
from codegen.problem_sources import (
    PROBLEM_SOURCE_REGISTRY,
    EvalSnapshotError,
    ProblemSourceConfigError,
    resolve_problem_source,
)
from config.settings import REPO_ROOT


def _approach(
    name: str, concepts: list[str], complexity: str, full: bool = True
) -> dict:
    return {
        "name": name,
        "ideaSummary": f"Synthetic idea {name}",
        "requiredConcepts": concepts,
        "unmappedConcepts": [],
        "prerequisiteLevel": "L4",
        "timeTypical": complexity,
        "timeWorst": complexity,
        "spaceWorst": "O(n)",
        "expectsFullPass": full,
    }


SAMPLE_APPROACHES = [
    _approach("CANARY_LINEAR", ["single-loop"], "O(n)"),
    _approach("CANARY_SORT", ["library-sort"], "O(n log n)"),
    _approach("CANARY_SLOW", ["backtracking"], "O(n^2)", False),
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_snapshot(
    root: Path,
    *,
    problems: list[dict] | None = None,
    selection_ids: list[str] | None = None,
    tamper_problems_sha: bool = False,
    tamper_selection_sha: bool = False,
    omit_file: str | None = None,
) -> tuple[Path, dict[str, str]]:
    root.mkdir(parents=True, exist_ok=True)
    if problems is None:
        problems = [
            {
                "id": "1263/C",
                "contest_id": "1263",
                "contest_start": 1575038100,
                "rating": 1400,
                "statement": "Problem C\r\nFind values\r\n",
                "time_limit": 1.5,
                "memory_limit": 256,
                "tests": [
                    {"input": "1\r\n5\r\n", "output": "0 1 2 5\n"},
                    {"input": "1\r\n1\r\n", "output": "0 1\r\n"},
                ],
                "extra_unconfirmed_field": {"nested": True},
            },
            {
                "id": "100/A",
                "contest_id": "100",
                "contest_start": 1300000000,
                "rating": 800,
                "statement": "Problem A\r\nSum two ints\r\n",
                "time_limit": 1.0,
                "memory_limit": 128,
                "tests": [{"input": "2 3\r\n", "output": "5\r\n"}],
            },
            {
                "id": "200/B",
                "contest_id": "200",
                "contest_start": 1340000000,
                "rating": 1000,
                "statement": "Problem B\nAverage\r\n",
                "time_limit": 2.0,
                "memory_limit": 512,
                "tests": [{"input": "2\r\n50 100\r\n", "output": "75\n"}],
            },
        ]
    if selection_ids is None:
        selection_ids = ["200/B", "1263/C", "100/A"]

    problems_bytes = json.dumps(problems, ensure_ascii=False, indent=2).encode("utf-8")
    selection_payload = {
        "seed": 42,
        "problem_source": "open-r1/codeforces",
        "official_tests_complete": True,
        "selection": [
            {
                "id": pid,
                "contest_id": pid.split("/")[0],
                "contest_start": 1500000000,
                "contest_date": "2019-11-29",
                "source_split": "train",
                "rating": 1200,
            }
            for pid in selection_ids
        ],
    }
    selection_bytes = json.dumps(
        selection_payload, ensure_ascii=False, indent=2
    ).encode("utf-8")

    problems_sha = "0" * 64 if tamper_problems_sha else _sha256_bytes(problems_bytes)
    selection_sha = "f" * 64 if tamper_selection_sha else _sha256_bytes(selection_bytes)
    manifest_payload = {
        "files": [
            {
                "file": "problems.json",
                "size": len(problems_bytes),
                "sha256": problems_sha,
            },
            {
                "file": "selection.json",
                "size": len(selection_bytes),
                "sha256": selection_sha,
            },
        ],
        "metadata": {
            "seed": 42,
            "problem_source": "open-r1/codeforces",
            "checker": "tokens",
            "m1_requires_complete_official_tests": True,
            "official_tests_complete": True,
        },
        "sha256": "a" * 64,
    }
    manifest_bytes = json.dumps(manifest_payload, ensure_ascii=False, indent=2).encode(
        "utf-8"
    )

    files_written = {
        "problems.json": problems_bytes,
        "selection.json": selection_bytes,
        "manifest.json": manifest_bytes,
    }
    hashes: dict[str, str] = {}
    for name, content in files_written.items():
        if name == omit_file:
            continue
        (root / name).write_bytes(content)
        hashes[name] = _sha256_bytes(content)
    return root, hashes


class EvalSnapshotTests(unittest.TestCase):
    _STRIPPED_ENV_KEYS = frozenset(
        {
            "JUDGE_URL",
            "JUDGE_API_KEY",
            "JUDGE_HOST",
            "GOOGLE_API_KEY",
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
        self.llm = Mock()
        self.llm.chat.side_effect = self._mock_llm_chat
        self.llm.chat_json.return_value = {
            "requiredConcepts": ["single-loop"],
            "unmappedConcepts": [],
            "timeTypical": "O(n)",
            "timeWorst": "O(n)",
        }
        self.judge = Mock()
        self.judge.evaluate.side_effect = lambda *args, **kwargs: summarize(
            [CaseResult("1", "AC", "3\n", "", 1)]
        )

    @staticmethod
    def _mock_llm_chat(prompt: str, *args: object) -> str:
        if "JSON ARRAY" in prompt:
            return json.dumps(SAMPLE_APPROACHES)
        if "C++17" in prompt:
            return "```cpp\n#include <iostream>\nint main() { return 0; }\n```"
        return "```python\nprint(1)\n```"

    def test_snapshot_loads_exact_selection_order_and_ignores_problems_and_seed(
        self,
    ) -> None:
        _, file_hashes = _write_snapshot(self.snapshot_dir)
        run_dir = self.root / "run_snap"
        pilot = Pilot(
            self.snapshot_dir,
            run_dir,
            PilotOptions(
                problems=1,
                seed=999,
                approaches=3,
                problem_source="eval-snapshot",
                eval_snapshot_dir=str(self.snapshot_dir),
                language="cpp17",
            ),
            llm=self.llm,
            judge=self.judge,
            clock=lambda: datetime(2026, 11, 13, 12, 0, tzinfo=UTC),
        )
        with (
            patch.dict(
                "os.environ",
                self._clean_env(
                    LLM_API_STYLE="gemini",
                    LLM_MODEL="gemma-4-31b-it",
                    JUDGE_HOST="a6000",
                ),
                clear=True,
            ),
            self.assertLogs("codegen", level="INFO") as logs,
        ):
            pilot.run(["P1"])

        p1_rows = pilot.load("P1")
        self.assertEqual([row["id"] for row in p1_rows], ["200/B", "1263/C", "100/A"])
        self.assertEqual(p1_rows[0]["time_limit_ms"], 2000)
        self.assertEqual(p1_rows[0]["memory_limit_mb"], 512)
        self.assertEqual(p1_rows[0]["statement"], "Problem B\nAverage\n")
        self.assertEqual(p1_rows[1]["time_limit_ms"], 1500)
        self.assertEqual(p1_rows[1]["statement"], "Problem C\nFind values\n")
        self.assertTrue(
            any("--problems" in line and "--seed" in line for line in logs.output)
        )

        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["problem_source"], "eval-snapshot")
        self.assertEqual(manifest["language"], "cpp17")
        self.assertEqual(manifest["dataset_id"], "guidelet/eval-codegen-v1")
        self.assertEqual(manifest["dataset_revision"], "c68defd4")
        self.assertEqual(manifest["dataset_problem_count"], 3)
        self.assertEqual(manifest["dataset_files_sha256"], file_hashes)
        self.assertEqual(manifest["selection"]["ids"], ["200/B", "1263/C", "100/A"])
        self.assertEqual(manifest["selection"]["problem_count"], 3)
        self.assertEqual(
            manifest["selection"]["ignored_for_selection"], ["problems", "seed"]
        )

    def test_snapshot_field_mapping_crlf_and_judge_tests(self) -> None:
        _write_snapshot(self.snapshot_dir)
        source = resolve_problem_source(
            PilotOptions(
                problem_source="eval-snapshot",
                eval_snapshot_dir=str(self.snapshot_dir),
            ),
            self.snapshot_dir,
        )
        tests_map = source.load_tests(["1263/C"])
        tests = tests_map["1263/C"]
        self.assertEqual(len(tests), 2)
        self.assertEqual(tests[0], JudgeTest("1", "1\n5\n", "0 1 2 5\n"))
        self.assertEqual(tests[1], JudgeTest("2", "1\n1\n", "0 1\n"))

    def test_snapshot_over_200_tests_are_not_truncated_and_batched_by_judge(
        self,
    ) -> None:
        many_tests = [{"input": f"{i}\r\n", "output": f"{i}\r\n"} for i in range(205)]
        _write_snapshot(
            self.snapshot_dir,
            problems=[
                {
                    "id": "300/A",
                    "contest_id": "300",
                    "contest_start": 1400000000,
                    "rating": 1200,
                    "statement": "Big suite\r\n",
                    "time_limit": 1.0,
                    "memory_limit": 256,
                    "tests": many_tests,
                }
            ],
            selection_ids=["300/A"],
        )
        client = HTTPJudgeClient("http://judge.test", "fake-key")
        batch_sizes: list[int] = []
        sent_languages: list[str] = []

        def fake_urlopen(request: object, **kwargs: object) -> io.BytesIO:
            body = json.loads(request.data)  # type: ignore[attr-defined]
            batch_sizes.append(len(body["tests"]))
            sent_languages.append(body["language"])
            return io.BytesIO(
                json.dumps(
                    {
                        "mode": "ONLINE_JUDGE",
                        "results": [
                            {
                                "id": item["id"],
                                "verdict": "AC",
                                "stdout": item["expected_output"],
                                "stderr": "",
                                "elapsedMs": 1,
                            }
                            for item in body["tests"]
                        ],
                    }
                ).encode("utf-8")
            )

        pilot = Pilot(
            self.snapshot_dir,
            self.root / "run_205",
            PilotOptions(
                approaches=1,
                problem_source="eval-snapshot",
                eval_snapshot_dir=str(self.snapshot_dir),
                language="cpp17",
            ),
            llm=self.llm,
            judge=client,
            clock=lambda: datetime(2026, 11, 13, 12, 0, tzinfo=UTC),
        )
        self.llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            "```cpp\nint main() { return 0; }\n```",
        ]
        with (
            patch.dict(
                "os.environ",
                self._clean_env(
                    LLM_API_STYLE="gemini",
                    LLM_MODEL="gemma-4-31b-it",
                    JUDGE_HOST="a6000",
                ),
                clear=True,
            ),
            patch(
                "codegen.judge.http_client.urllib.request.urlopen",
                side_effect=fake_urlopen,
            ),
        ):
            pilot.run(["P1", "P2", "P3", "P4"])

        self.assertEqual(batch_sizes, [200, 5])
        self.assertEqual(sent_languages, ["cpp17", "cpp17"])
        judged = pilot.load("P4")
        self.assertEqual(judged[0]["counts"]["AC"], 205)

    def test_snapshot_errors_fail_before_llm_calls(self) -> None:
        cases = [
            ("tamper_problems", {"tamper_problems_sha": True}),
            ("tamper_selection", {"tamper_selection_sha": True}),
            ("missing_manifest", {"omit_file": "manifest.json"}),
            ("missing_problems", {"omit_file": "problems.json"}),
            ("missing_selection", {"omit_file": "selection.json"}),
            ("missing_selected_id", {"selection_ids": ["200/B", "999/Z"]}),
        ]
        for label, kwargs in cases:
            with self.subTest(case=label):
                snap_dir = self.root / f"bad_{label}"
                _write_snapshot(snap_dir, **kwargs)
                self.llm.reset_mock()
                run_dir = self.root / f"run_bad_{label}"
                pilot = Pilot(
                    snap_dir,
                    run_dir,
                    PilotOptions(
                        problem_source="eval-snapshot",
                        eval_snapshot_dir=str(snap_dir),
                        language="cpp17",
                    ),
                    llm=self.llm,
                    judge=self.judge,
                )
                with patch.dict("os.environ", self._clean_env(), clear=True):
                    with self.assertRaises(EvalSnapshotError):
                        pilot.run(["P1", "P2"])
                self.llm.chat.assert_not_called()
                self.llm.chat_json.assert_not_called()
                self.assertFalse((run_dir / "manifest.json").exists())

    def test_snapshot_invalid_pydantic_payload_raises_eval_snapshot_error(self) -> None:
        bad_problems = [
            {
                "id": "1263/C",
                "rating": 1400,
                "statement": "Test",
                "time_limit": -1.0,
                "memory_limit": 256,
                "tests": [{"input": "1\n", "output": "1\n"}],
            }
        ]
        _write_snapshot(
            self.snapshot_dir, problems=bad_problems, selection_ids=["1263/C"]
        )
        pilot = Pilot(
            self.snapshot_dir,
            self.root / "run_bad_pydantic",
            PilotOptions(
                problem_source="eval-snapshot",
                eval_snapshot_dir=str(self.snapshot_dir),
            ),
            llm=self.llm,
        )
        with patch.dict("os.environ", self._clean_env(), clear=True):
            with self.assertRaises(EvalSnapshotError):
                pilot.run(["P1", "P2"])
        self.llm.chat.assert_not_called()

    def test_startup_config_validation_rejects_invalid_combinations(self) -> None:
        with self.assertRaises(ProblemSourceConfigError):
            resolve_problem_source(
                PilotOptions(problem_source="eval-snapshot", eval_snapshot_dir=None),
                self.root,
            )
        with self.assertRaises(ProblemSourceConfigError):
            resolve_problem_source(
                PilotOptions(
                    problem_source="openr1", eval_snapshot_dir=str(self.snapshot_dir)
                ),
                self.root,
            )
        with self.assertRaises(ProblemSourceConfigError):
            resolve_problem_source(
                PilotOptions(
                    problem_source="eval-snapshot",
                    eval_snapshot_dir=str(self.snapshot_dir),
                    include_problem_ids=("100/A",),
                ),
                self.root,
            )
        _write_snapshot(self.snapshot_dir)
        source = resolve_problem_source(
            PilotOptions(
                problem_source="eval-snapshot",
                eval_snapshot_dir=str(self.snapshot_dir),
                problem_ids=("200/B",),
            ),
            self.root,
        )
        subset = source.select_problems(
            problems=10,
            seed=42,
            problem_ids=("200/B",),
            include_problem_ids=(),
            require_complete_tests=False,
        )
        self.assertEqual([row["id"] for row in subset.problems], ["200/B"])
        self.assertEqual(subset.selection_manifest["ids"], ["200/B"])
        self.assertEqual(subset.selection_manifest["problem_count"], 1)
        with self.assertRaises(ProblemSourceConfigError):
            source.select_problems(
                problems=10,
                seed=42,
                problem_ids=("999/Z",),
                include_problem_ids=(),
                require_complete_tests=False,
            )
        with self.assertRaises(ProblemSourceConfigError):
            source.select_problems(
                problems=10,
                seed=42,
                problem_ids=("200/B", "200/B"),
                include_problem_ids=(),
                require_complete_tests=False,
            )
        with self.assertRaises(ProblemSourceConfigError):
            resolve_problem_source(
                PilotOptions(problem_source="unknown-source"),
                self.root,
            )
        with patch("codegen.pilot.load_dotenv"):
            self.assertEqual(
                main(
                    [
                        "--problem-source",
                        "eval-snapshot",
                        "--run-dir",
                        str(self.root / "cli_bad"),
                    ]
                ),
                2,
            )


class LanguageAndExportTests(unittest.TestCase):
    _STRIPPED_ENV_KEYS = EvalSnapshotTests._STRIPPED_ENV_KEYS
    _clean_env = EvalSnapshotTests._clean_env

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.snapshot_dir = self.root / "snapshot"
        _write_snapshot(self.snapshot_dir)
        self.llm = Mock()
        self.llm.chat.side_effect = self._mock_llm_chat
        self.llm.chat_json.return_value = {
            "requiredConcepts": ["single-loop"],
            "unmappedConcepts": [],
            "timeTypical": "O(n)",
            "timeWorst": "O(n)",
        }
        self.judge = Mock()
        self.judge.evaluate.side_effect = lambda *args, **kwargs: summarize(
            [CaseResult("1", "AC", "3\n", "", 1)]
        )

    @staticmethod
    def _mock_llm_chat(prompt: str, *args: object) -> str:
        if "JSON ARRAY" in prompt:
            return json.dumps(SAMPLE_APPROACHES)
        if "C++17" in prompt:
            return "```cpp\n#include <iostream>\nint main() { return 0; }\n```"
        return "```python\nprint(1)\n```"

    def test_language_registry_and_cpp_code_extraction(self) -> None:
        self.assertIn("python3", LANGUAGE_REGISTRY)
        self.assertIn("cpp17", LANGUAGE_REGISTRY)
        cpp_spec = resolve_language("cpp17")
        self.assertEqual(cpp_spec.judge_runtime, "cpp17")
        self.assertEqual(cpp_spec.p3_template_name, "p3_code_cpp17")
        self.assertEqual(cpp_spec.p5_template_name, "p5_fidelity_cpp17")

        text = (
            "```python\nprint(1)\n```\n"
            "```cpp\nint old() { return 1; }\n```\n"
            "```c++\r\n#include <iostream>\r\nint main() { return 0; }\r\n```"
        )
        self.assertEqual(
            extract_cpp_code(text), "#include <iostream>\nint main() { return 0; }\n"
        )
        for bad in (
            "int main() {}",
            "```python\nprint(1)\n```",
            "```cpp\n   \n```",
            "```cpp\n" + "x" * 65537 + "\n```",
        ):
            with self.assertRaises(ValueError):
                extract_cpp_code(bad)

        with self.assertRaises(ValueError):
            resolve_language("rust")

    def test_cpp17_end_to_end_templates_prompt_version_judge_and_export(self) -> None:
        run_dir = self.root / "run_m1"
        pilot = Pilot(
            self.snapshot_dir,
            run_dir,
            PilotOptions(
                approaches=3,
                problem_source="eval-snapshot",
                eval_snapshot_dir=str(self.snapshot_dir),
                eval_snapshot_revision="rev12345",
                language="cpp17",
            ),
            llm=self.llm,
            judge=self.judge,
            clock=lambda: datetime(2026, 11, 13, 12, 0, tzinfo=UTC),
        )
        env = self._clean_env(
            LLM_API_STYLE="gemini",
            LLM_MODEL="gemma-4-31b-it",
        )
        with patch.dict("os.environ", env, clear=True):
            pilot.run(["P1", "P2", "P3", "P4", "P5", "P6"])

        p3_template = (REPO_ROOT / "codegen/prompts/p3_code_cpp17.txt").read_text(
            encoding="utf-8"
        )
        p5_template = (REPO_ROOT / "codegen/prompts/p5_fidelity_cpp17.txt").read_text(
            encoding="utf-8"
        )
        expected_p3_pv = (
            "p3_code_cpp17@"
            + hashlib.sha256(p3_template.encode("utf-8")).hexdigest()[:12]
        )
        expected_p5_pv = (
            "p5_fidelity_cpp17@"
            + hashlib.sha256(p5_template.encode("utf-8")).hexdigest()[:12]
        )

        # Verify P3 and P5 prompts used C++17 templates.
        p3_prompts = [
            call.args[0]
            for call in self.llm.chat.call_args_list
            if "JSON ARRAY" not in call.args[0]
        ]
        self.assertEqual(len(p3_prompts), 9)
        self.assertTrue(all("C++17" in p and "```cpp" in p for p in p3_prompts))
        p5_prompts = [call.args[0] for call in self.llm.chat_json.call_args_list]
        self.assertEqual(len(p5_prompts), 9)
        self.assertTrue(all("C++17 code" in p for p in p5_prompts))

        # Verify Judge received language="cpp17".
        self.assertEqual(self.judge.evaluate.call_count, 9)
        for call in self.judge.evaluate.call_args_list:
            self.assertEqual(call.args[1], "cpp17")

        # Verify manifest & provenance.
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["language"], "cpp17")
        self.assertEqual(manifest["dataset_revision"], "rev12345")
        self.assertEqual(manifest["prompt_version"]["P3"], expected_p3_pv)
        self.assertEqual(manifest["prompt_version"]["P5"], expected_p5_pv)

        # Verify codes_export.jsonl fields & order.
        exported = read_jsonl(run_dir / "codes_export.jsonl")
        self.assertEqual(len(exported), 9)
        expected_fields = {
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
        for idx, row in enumerate(exported):
            self.assertEqual(set(row.keys()), expected_fields)
            self.assertEqual(row["approach_index"], idx % 3)
            self.assertEqual(row["approach_id"], f"A{(idx % 3) + 1}")
            self.assertEqual(row["language"], "cpp17")
            self.assertEqual(row["model_id"], "gemma-4-31b-it")
            self.assertEqual(row["revision"], "gemma-4-31b-it@2026-11-13")
            self.assertEqual(row["serving_mode"], "api")
            self.assertEqual(row["prompt_version"], expected_p3_pv)
            self.assertEqual(row["dataset_id"], "guidelet/eval-codegen-v1")
            self.assertEqual(row["dataset_revision"], "rev12345")
            self.assertEqual(row["run_id"], "run_m1")
            self.assertEqual(row["created_at"], manifest["created_at"])

    def test_p1_p2_p3_p5_p6_without_p4_succeeds(self) -> None:
        run_dir = self.root / "run_no_p4"
        pilot = Pilot(
            self.snapshot_dir,
            run_dir,
            PilotOptions(
                approaches=3,
                problem_source="eval-snapshot",
                eval_snapshot_dir=str(self.snapshot_dir),
                language="cpp17",
            ),
            llm=self.llm,
            clock=lambda: datetime(2026, 11, 13, 12, 0, tzinfo=UTC),
        )
        with patch.dict("os.environ", self._clean_env(), clear=True):
            pilot.run(["P1", "P2", "P3", "P5", "P6"])
        self.assertFalse((run_dir / "judge_results.jsonl").exists())
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["code_valid_rate"]["numerator"], 9)
        self.assertIsNone(metrics["ac_rate"]["value"])
        self.assertTrue((run_dir / "codes_export.jsonl").exists())

    def test_codes_export_excludes_failed_preserves_index_and_nulls_legacy_provenance(
        self,
    ) -> None:
        run_dir = self.root / "run_export_edge"
        pilot = Pilot(
            self.snapshot_dir,
            run_dir,
            PilotOptions(
                approaches=3,
                problem_source="eval-snapshot",
                eval_snapshot_dir=str(self.snapshot_dir),
                language="cpp17",
                retry_failed=True,
            ),
            llm=self.llm,
            clock=lambda: datetime(2026, 11, 13, 12, 0, tzinfo=UTC),
        )
        with patch.dict("os.environ", self._clean_env(), clear=True):
            pilot.run(["P1"])
        problems = pilot.load("P1")[:1]
        write_jsonl(run_dir / "pilot_problems.jsonl", problems)
        pid = problems[0]["id"]
        write_jsonl(
            run_dir / "approaches.jsonl",
            [
                {
                    "problem_id": pid,
                    "approach_id": f"A{i}",
                    "json_valid": True,
                    "parse_error": None,
                    "approach": item,
                }
                for i, item in enumerate(SAMPLE_APPROACHES, 1)
            ],
        )
        # Seed A1 as legacy valid record missing provenance fields; A2 fails; A3 generates cleanly.
        legacy_cpp = "int main() { return 0; }\n"
        legacy_sha = _sha256_bytes(legacy_cpp.encode("utf-8"))
        prompt_a1 = pilot.prompt(
            "P3",
            PROBLEM=pilot.problem_text(problems[0]),
            APPROACH=json.dumps(SAMPLE_APPROACHES[0], ensure_ascii=False),
        )
        write_jsonl(
            run_dir / "codes.jsonl",
            [
                {
                    "problem_id": pid,
                    "approach_id": "A1",
                    "code_valid": True,
                    "source": legacy_cpp,
                    "code_error": None,
                    "source_sha256": legacy_sha,
                    "prompt_sha256": _sha256_bytes(prompt_a1.encode("utf-8")),
                }
            ],
        )
        self.llm.chat.side_effect = [
            "no fence here",
            "```cpp\nint main() { return 1; }\n```",
        ]
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it"),
            clear=True,
        ):
            pilot.p3()

        exported = read_jsonl(run_dir / "codes_export.jsonl")
        self.assertEqual(len(exported), 2)
        # A1 kept index 0 with null provenance; A2 failed and omitted; A3 has index 2!
        self.assertEqual(exported[0]["approach_id"], "A1")
        self.assertEqual(exported[0]["approach_index"], 0)
        for field in PROVENANCE_FIELDS:
            self.assertIsNone(exported[0][field])
        self.assertEqual(exported[1]["approach_id"], "A3")
        self.assertEqual(exported[1]["approach_index"], 2)
        self.assertEqual(exported[1]["model_id"], "gemma-4-31b-it")

    def test_openr1_default_python3_export_and_manifest_compatibility(self) -> None:
        run_dir = self.root / "run_openr1_default"
        pilot = Pilot(
            self.root,
            run_dir,
            PilotOptions(problems=1, approaches=1),
            llm=self.llm,
            judge=self.judge,
            clock=lambda: datetime(2026, 11, 13, 0, 0, tzinfo=UTC),
        )
        fake_problem = {
            "id": "s/1",
            "title": "Sum",
            "rating": 800,
            "statement": "Sum",
            "input_spec": "n <= 10",
            "output_spec": "sum",
            "constraints": "n <= 10",
            "has_constraint_evidence": True,
            "time_limit_ms": 1000,
            "memory_limit_mb": 256,
            "n_tests": 1,
            "is_interactive": False,
            "official_tests_complete": True,
            "testset_size": 1,
        }
        self.llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            "```python\nprint(1)\n```",
        ]
        with (
            patch.dict("os.environ", self._clean_env(), clear=True),
            patch("codegen.pilot.accepted_counts", return_value={"s/1": 2}),
            patch("codegen.pilot.iter_problems", return_value=iter([fake_problem])),
            patch(
                "codegen.pilot.official_tests",
                return_value={"s/1": [JudgeTest("1", "1\n", "1\n")]},
            ),
        ):
            pilot.run(["P1", "P2", "P3", "P4", "P5", "P6"])

        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        stripped = {k: v for k, v in manifest.items() if k not in PROVENANCE_FIELDS}
        self.assertEqual(
            list(stripped.keys()),
            [
                "schema_version",
                "concept_catalog",
                "created_at",
                "updated_at",
                "model",
                "api_style",
                "provider",
                "thinking",
                "max_output_tokens",
                "llm_timeout_seconds",
                "model_relationship",
                "temperature",
                "seed",
                "git_commit",
                "git_dirty",
                "options",
                "prompt_templates",
                "system_prompt",
                "schemas",
                "data_root",
                "data_manifest",
                "data_manifest_sha256",
                "executions",
                "source_sha256",
                "seed_derivation",
                "selection",
                "llm_usage",
                "step_timings_seconds",
                "wall_time_seconds",
                "finished_at",
                "end_to_end_seconds",
            ],
        )

        exported = read_jsonl(run_dir / "codes_export.jsonl")
        self.assertEqual(len(exported), 1)
        self.assertEqual(exported[0]["language"], "python3")
        self.assertIsNone(exported[0]["dataset_id"])
        self.assertIsNone(exported[0]["dataset_revision"])
        self.assertEqual(exported[0]["run_id"], "run_openr1_default")
        self.assertEqual(exported[0]["created_at"], manifest["created_at"])

    def test_snapshot_rejects_duplicate_empty_and_malformed_json(self) -> None:
        base = self.root / "bad_snapshots"

        dup_dir, _ = _write_snapshot(base / "dup_sel", selection_ids=["100/A", "100/A"])
        empty_dir, _ = _write_snapshot(base / "empty_sel", selection_ids=[])
        bad_json_dir, _ = _write_snapshot(base / "bad_json")
        (bad_json_dir / "problems.json").write_text("{not-json", encoding="utf-8")

        malformed_manifest_dir, _ = _write_snapshot(base / "bad_manifest")
        (malformed_manifest_dir / "manifest.json").write_text(
            json.dumps({"files": [{"file": "problems.json", "sha256": 123}]}),
            encoding="utf-8",
        )

        for label, bad_dir in (
            ("duplicate_selection_id", dup_dir),
            ("empty_selection", empty_dir),
            ("invalid_json", bad_json_dir),
            ("malformed_manifest", malformed_manifest_dir),
        ):
            with self.subTest(case=label):
                self.llm.reset_mock()
                pilot = Pilot(
                    bad_dir,
                    self.root / f"run_{label}",
                    PilotOptions(
                        problem_source="eval-snapshot",
                        eval_snapshot_dir=str(bad_dir),
                        language="cpp17",
                    ),
                    llm=self.llm,
                    judge=self.judge,
                )
                with self.assertRaises(EvalSnapshotError):
                    pilot.run(["P1"])
                self.llm.chat.assert_not_called()

    def test_cli_eval_snapshot_cpp17_without_p4_and_invalid_cli_returns_2(self) -> None:
        snapshot_dir, hashes = _write_snapshot(self.snapshot_dir)
        run_dir = self.root / "cli_eval_cpp17"
        fake_now = datetime(2026, 11, 13, 0, 0, tzinfo=UTC)
        with (
            patch("codegen.pilot.load_dotenv"),
            patch.dict("os.environ", self._clean_env(), clear=True),
            patch("codegen.pilot.LLMClient.from_env", return_value=self.llm),
            patch("codegen.pilot.utc_now", return_value=fake_now),
            patch("codegen.pilot.now", return_value="2026-11-13T00:00:00+07:00"),
            patch("codegen.pilot.time.monotonic", return_value=10.0),
        ):
            exit_code = main(
                [
                    "--problem-source",
                    "eval-snapshot",
                    "--eval-snapshot-dir",
                    str(snapshot_dir),
                    "--eval-snapshot-revision",
                    "c68defd4",
                    "--language",
                    "cpp17",
                    "--approaches",
                    "3",
                    "--steps",
                    "P1,P2,P3,P5,P6",
                    "--run-dir",
                    str(run_dir),
                ]
            )
        self.assertEqual(exit_code, 0)

        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["language"], "cpp17")
        self.assertEqual(manifest["problem_source"], "eval-snapshot")
        self.assertEqual(manifest["dataset_id"], "guidelet/eval-codegen-v1")
        self.assertEqual(manifest["dataset_revision"], "c68defd4")
        self.assertEqual(manifest["dataset_problem_count"], 3)
        self.assertEqual(
            manifest["dataset_files_sha256"]["problems.json"],
            hashes["problems.json"],
        )
        self.assertTrue(manifest["prompt_version"]["P3"].startswith("p3_code_cpp17@"))
        self.assertTrue(
            manifest["prompt_version"]["P5"].startswith("p5_fidelity_cpp17@")
        )
        self.assertFalse((run_dir / "judge_results.jsonl").exists())
        self.assertTrue((run_dir / "metrics.json").exists())
        self.assertTrue((run_dir / "report.md").exists())

        exported = read_jsonl(run_dir / "codes_export.jsonl")
        self.assertEqual(len(exported), 9)
        self.assertTrue(all(row["language"] == "cpp17" for row in exported))
        self.assertTrue(all(row["run_id"] == "cli_eval_cpp17" for row in exported))

        for bad_args in (
            ["--problem-source", "eval-snapshot", "--run-dir", str(self.root / "bad1")],
            [
                "--problem-source",
                "eval-snapshot",
                "--eval-snapshot-dir",
                str(snapshot_dir),
                "--problem-ids",
                "100/A",
                "--run-dir",
                str(self.root / "bad2"),
            ],
        ):
            with (
                self.subTest(bad_args=bad_args),
                patch("codegen.pilot.load_dotenv"),
                patch.dict("os.environ", self._clean_env(), clear=True),
                patch("codegen.pilot.LLMClient.from_env") as llm_factory,
                self.assertLogs("codegen.pilot", level="ERROR"),
            ):
                self.assertEqual(main(bad_args), 2)
                llm_factory.assert_not_called()

    def test_problem_source_registry_contains_both_strategies(self) -> None:
        self.assertIn("openr1", PROBLEM_SOURCE_REGISTRY)
        self.assertIn("eval-snapshot", PROBLEM_SOURCE_REGISTRY)


if __name__ == "__main__":
    unittest.main()
