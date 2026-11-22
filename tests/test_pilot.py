import hashlib
import io
import json
import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from codegen.fidelity.case_studies import case_study_section
from codegen.fidelity.metrics import (
    compute_metrics,
    distinct_approaches,
    jaccard,
    normalize_complexity,
)
from codegen.judge.http_client import (
    CaseResult,
    JudgeConfigError,
    JudgeTest,
    summarize,
)
from codegen.pilot import (
    PROVENANCE_FIELDS,
    SERVING_MODES,
    Pilot,
    PilotOptions,
    ProvenanceError,
    extract_python_code,
    format_prompt_version,
    format_revision,
    main,
    read_jsonl,
    resolve_llm_identity,
    resolve_serving_mode,
    write_jsonl,
)
from config.settings import REPO_ROOT


def approach(name, concepts, complexity, full=True):
    return {
        "name": name,
        "ideaSummary": "Synthetic idea " + name,
        "requiredConcepts": concepts,
        "unmappedConcepts": [],
        "prerequisiteLevel": "L4",
        "timeTypical": complexity,
        "timeWorst": complexity,
        "spaceWorst": "O(n)",
        "expectsFullPass": full,
    }


APPROACHES = [
    approach("CANARY_LINEAR", ["single-loop"], "O(n)"),
    approach("CANARY_SORT", ["library-sort"], "O(n log n)"),
    approach("CANARY_SLOW", ["backtracking"], "O(n^2)", False),
]


def problem(pid):
    return {
        "id": pid,
        "title": "Synthetic sum",
        "rating": 800,
        "statement": "Sum the integers",
        "input_spec": "n <= 10",
        "output_spec": "Print sum",
        "constraints": "n <= 10",
        "has_constraint_evidence": True,
        "time_limit_ms": 1000,
        "memory_limit_mb": 256,
        "n_tests": 2,
        "is_interactive": False,
        "official_tests_complete": False,
        "testset_size": 3,
    }


class PilotTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.llm = Mock()
        self.llm.chat.side_effect = lambda prompt, *args: (
            json.dumps(APPROACHES)
            if "JSON ARRAY" in prompt
            else "```python\nprint(sum(map(int, input().split())))\n```"
        )
        self.llm.chat_json.return_value = {
            "requiredConcepts": ["single-loop"],
            "unmappedConcepts": [],
            "timeTypical": "O(n)",
            "timeWorst": "O(n)",
        }
        self.judge = Mock()
        self.judge.evaluate.side_effect = [
            summarize([CaseResult("1", verdict, "", "", 1)])
            for verdict in ("AC", "WA", "TLE") * 2
        ]
        self.pilot = Pilot(
            self.root,
            self.root / "run",
            PilotOptions(problems=2),
            llm=self.llm,
            judge=self.judge,
        )

    def execute(self, steps=None):
        with (
            patch("codegen.pilot.accepted_counts", return_value={"s/1": 2, "s/2": 1}),
            patch(
                "codegen.pilot.iter_problems",
                return_value=iter([problem("s/1"), problem("s/2")]),
            ),
            patch(
                "codegen.pilot.official_tests",
                side_effect=lambda root, ids: {
                    ids[0]: [JudgeTest("1", "1 2\n", "3\n")]
                },
            ),
        ):
            self.pilot.run(steps or ["P1", "P2", "P3", "P4", "P5", "P6"])

    def test_full_mock_pipeline_and_p6_numerators(self):
        self.execute()
        metrics = json.loads(
            (self.pilot.run_dir / "metrics.json").read_text(encoding="utf-8")
        )
        self.assertEqual(metrics["json_valid_rate"]["numerator"], 6)
        self.assertEqual(
            metrics["ac_rate"], {"numerator": 2, "denominator": 6, "value": 2 / 6}
        )
        self.assertEqual(metrics["adjusted_correct_rate"]["numerator"], 4)
        self.assertEqual(metrics["expected_tle"], 2)
        self.assertEqual(
            metrics["distinct_per_problem"], {"average": 3, "min": 3, "max": 3}
        )
        self.assertEqual(len(read_jsonl(self.pilot.run_dir / "codes.jsonl")), 6)
        report = (self.pilot.run_dir / "report.md").read_text(encoding="utf-8")
        self.assertIn("2/6", report)
        self.assertIn("uncalibrated", report)
        manifest = json.loads(
            (self.pilot.run_dir / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertIn("prompt_templates", manifest)
        self.assertEqual(manifest["selection"]["ids"], ["s/1", "s/2"])

    def test_p5_is_independent_of_declared_approach(self):
        self.execute()
        self.assertEqual(self.llm.chat_json.call_count, 6)
        for call in self.llm.chat_json.call_args_list:
            prompt = call.args[0]
            self.assertIn("print(sum", prompt)
            self.assertNotIn("CANARY_", prompt)
            self.assertNotIn("expectsFullPass", prompt)
            self.assertNotIn("ideaSummary", prompt)

    def test_gemini_manifest_and_report_usage_without_changing_metrics(self):
        raw = self.pilot.run_dir / "raw/P2/synthetic"
        raw.mkdir(parents=True)
        (raw / "one.meta.json").write_text(
            json.dumps({"step": "P2", "status": 200, "latency_seconds": 2})
        )
        (raw / "one.parsed.json").write_text(
            json.dumps(
                {
                    "usageMetadata": {
                        "promptTokenCount": 10,
                        "candidatesTokenCount": 20,
                        "thoughtsTokenCount": 30,
                        "totalTokenCount": 60,
                    }
                }
            )
        )
        with patch.dict(
            "os.environ",
            {
                "LLM_API_STYLE": "gemini",
                "LLM_MODEL": "gemma-4-31b-it",
                "GOOGLE_API_KEY": "fake-private-key",
            },
        ):
            self.execute()
        manifest = json.loads(
            (self.pilot.run_dir / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["provider"], "google-ai-studio")
        self.assertEqual(manifest["thinking"]["mode"], "provider-default")
        self.assertEqual(manifest["llm_usage"]["totals"]["total_tokens"], 60)
        self.assertNotIn(
            "fake-private-key",
            (self.pilot.run_dir / "manifest.json").read_text(encoding="utf-8"),
        )
        report = (self.pilot.run_dir / "report.md").read_text(encoding="utf-8")
        self.assertIn(
            "Model: Gemma 4 31B qua Google AI Studio; module sinh test dùng cùng model qua Ollama Cloud",
            report,
        )
        self.assertIn("| P2 | 1 | 10 | 50 | 30 | 60 |", report)

    def test_record_failure_does_not_stop_next_problem(self):
        replies = [RuntimeError("synthetic service failure"), json.dumps(APPROACHES)]
        self.llm.chat.side_effect = replies
        self.execute(["P1", "P2"])
        rows = read_jsonl(self.pilot.run_dir / "approaches.jsonl")
        self.assertEqual(sum(row["json_valid"] for row in rows), 3)
        self.assertEqual(len(rows), 6)

    def test_p6_rerun_reads_files_without_network(self):
        self.execute()
        self.llm.reset_mock()
        self.judge.reset_mock()
        self.pilot.run(["P6"])
        self.llm.chat.assert_not_called()
        self.llm.chat_json.assert_not_called()
        self.judge.evaluate.assert_not_called()

    def test_retry_failed_reuses_successful_p3_and_p5(self):
        self.execute()
        self.pilot.options = replace(self.pilot.options, retry_failed=True)
        self.llm.reset_mock()
        self.execute(["P3", "P5"])
        self.llm.chat.assert_not_called()
        self.llm.chat_json.assert_not_called()
        self.assertEqual(len(self.pilot.load("P3")), 6)
        self.assertEqual(len(self.pilot.load("P5")), 6)

    def test_retry_failed_does_not_reuse_code_after_approach_changes(self):
        self.execute()
        self.pilot.options = replace(self.pilot.options, retry_failed=True)
        rows = self.pilot.load("P2")
        rows[0]["approach"]["ideaSummary"] += " changed algorithm"
        path = self.pilot.run_dir / "approaches.jsonl"
        path.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )
        self.llm.reset_mock()
        self.execute(["P3"])
        self.assertEqual(self.llm.chat.call_count, 1)

    def test_cli_reports_record_errors_in_later_steps(self):
        for step, field in (("P3", "code_error"), ("P4", "error"), ("P5", "error")):
            with (
                self.subTest(step=step),
                patch("codegen.pilot.Pilot") as factory,
                patch("codegen.pilot.load_dotenv"),
            ):
                factory.return_value.load.return_value = [{field: "synthetic failure"}]
                self.assertEqual(
                    main(["--steps", step, "--run-dir", str(self.root / "cli")]), 1
                )

    def test_resume_p2_reuses_only_validated_complete_checkpoint(self):
        self.execute(["P1", "P2"])
        before = read_jsonl(self.pilot.run_dir / "approaches.jsonl")
        self.llm.reset_mock()
        resumed = Pilot(
            self.root,
            self.pilot.run_dir,
            PilotOptions(problems=2, resume_p2=True),
            llm=self.llm,
            judge=self.judge,
        )
        resumed.run(["P2"])
        self.llm.chat.assert_not_called()
        self.assertEqual(read_jsonl(self.pilot.run_dir / "approaches.jsonl"), before)

    def test_bad_jsonl_line_isolated(self):
        path = self.root / "records.jsonl"
        path.write_text('{}\nwrong\n{"ok": true}\n')
        records = read_jsonl(path)
        self.assertEqual(len(records), 3)
        self.assertIn("record_error", records[1])
        self.assertTrue(records[2]["ok"])

    def test_markdown_last_python_fence_and_crlf(self):
        text = "```python\nprint(1)\n```\n```cpp\nignored\n```\n```python\r\nprint(2)\r\n```"
        self.assertEqual(extract_python_code(text), "print(2)\n")
        for text in ("print(1)", "```python\n" + "x" * 65537 + "\n```"):
            with self.assertRaises(ValueError):
                extract_python_code(text)

    def test_complexity_normalization(self):
        self.assertEqual(normalize_complexity("O( n * log(n) )"), "nlogn")
        self.assertEqual(normalize_complexity("n log n"), "nlogn")
        self.assertEqual(normalize_complexity("O(n**2)"), normalize_complexity("O(n²)"))
        self.assertNotEqual(
            normalize_complexity("O(n)"), normalize_complexity("O(n^2)")
        )

    def test_jaccard_and_dedup(self):
        self.assertEqual(
            jaccard(["array-1d", "single-loop"], ["single-loop", "array-1d"]), 1
        )
        self.assertEqual(jaccard(["two-pointers"], ["two pointers"]), 0)
        self.assertEqual(jaccard([], []), 0)
        self.assertEqual(jaccard(["a", "b"], ["b", "c"]), 1 / 3)
        duplicate = {**APPROACHES[0], "name": "Another implementation"}
        self.assertEqual(len(distinct_approaches([*APPROACHES, duplicate])), 3)

    def test_mock_verdicts_excluded_from_metrics(self):
        metrics = compute_metrics(
            [problem("s/1")], [], [], [{"verdict": "AC", "is_mock": True}], []
        )
        self.assertIsNone(metrics["ac_rate"]["value"])
        self.assertEqual(metrics["ac_rate"]["denominator"], 0)

    def test_bfs_popcount_case_study_detected_and_missed(self):
        from codegen.pilot import write_jsonl

        run = self.pilot.run_dir
        key = {"problem_id": "1225/C", "approach_id": "A3"}
        write_jsonl(
            run / "approaches.jsonl",
            [{**key, "approach": approach("State-Space BFS", ["BFS"], "O(31^k)")}],
        )
        write_jsonl(
            run / "codes.jsonl",
            [
                {
                    **key,
                    "source": "# popcount\nfor k in range(1,100001):\n    target = n-k*p\n    if bin(target).count('1') <= k:\n        print(k)\n",
                }
            ],
        )
        write_jsonl(
            run / "judge_results.jsonl",
            [
                {
                    **key,
                    "verdict": "AC",
                    "counts": {"AC": 50},
                    "judged_at": "2026-10-28",
                    "retained_from": "2026-10-28",
                }
            ],
        )
        write_jsonl(
            run / "pilot_problems.jsonl",
            [{"id": "641/A", "n_tests": 31, "official_tests_complete": False}],
        )
        for matched, expected in ((False, "P5 bắt đúng"), (True, "P5 bỏ sót")):
            write_jsonl(
                run / "fidelity.jsonl",
                [
                    {
                        **key,
                        "inference_valid": True,
                        "concept_match": matched,
                        "complexity_match": matched,
                        "inferred": {"timeTypical": "O(log n)"},
                    }
                ],
            )
            rendered = case_study_section(run)
            self.assertIn(expected, rendered)
            self.assertIn("AC=50/50", rendered)
            self.assertIn("31 official_tests", rendered)
            self.assertIn("Trường hợp tiêu biểu", rendered)
        write_jsonl(
            run / "judge_results.jsonl",
            [{**key, "verdict": "AC", "counts": {"AC": 50}}],
        )
        self.assertNotIn("Trường hợp tiêu biểu", case_study_section(run))


class PilotJudgeModeTests(unittest.TestCase):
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

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.llm = Mock()
        self.llm.chat.side_effect = lambda prompt, *args: (
            json.dumps(APPROACHES)
            if "JSON ARRAY" in prompt
            else "```python\nprint(sum(map(int, input().split())))\n```"
        )
        self.llm.chat_json.return_value = {
            "requiredConcepts": ["single-loop"],
            "unmappedConcepts": [],
            "timeTypical": "O(n)",
            "timeWorst": "O(n)",
        }

    def execute_pilot(self, pilot, steps):
        with (
            patch("codegen.pilot.accepted_counts", return_value={"s/1": 2, "s/2": 1}),
            patch(
                "codegen.pilot.iter_problems",
                return_value=iter([problem("s/1"), problem("s/2")]),
            ),
            patch(
                "codegen.pilot.official_tests",
                side_effect=lambda root, ids: {
                    ids[0]: [JudgeTest("1", "1 2\n", "3\n")]
                },
            ),
        ):
            pilot.run(steps)

    def test_pipeline_with_p4_auto_missing_env_fails_before_llm(self):
        envs = [
            {},
            {"JUDGE_URL": "http://secret-judge.test"},
            {"JUDGE_URL": "http://secret-judge.test", "JUDGE_API_KEY": ""},
        ]
        for index, env in enumerate(envs):
            with self.subTest(index=index, keys=sorted(env)):
                self.llm.reset_mock()
                pilot = Pilot(
                    self.root,
                    self.root / f"run_fail_{index}",
                    PilotOptions(problems=2, judge_mode="auto"),
                    llm=self.llm,
                )
                with patch.dict("os.environ", self._clean_env(**env), clear=True):
                    with self.assertRaises(JudgeConfigError) as caught:
                        self.execute_pilot(pilot, ["P1", "P2", "P3", "P4", "P5", "P6"])
                self.assertEqual(self.llm.call_count, 0)
                self.assertEqual(self.llm.chat.call_count, 0)
                self.assertEqual(self.llm.chat_json.call_count, 0)
                self.assertIn("JUDGE_API_KEY", str(caught.exception))
                self.assertNotIn("secret-judge.test", str(caught.exception))
                self.assertFalse((pilot.run_dir / "manifest.json").exists())

    def test_pipeline_p1_to_p3_only_auto_missing_env_runs_normally(self):
        pilot = Pilot(
            self.root,
            self.root / "run_p1_p3",
            PilotOptions(problems=2, judge_mode="auto"),
            llm=self.llm,
        )
        with patch.dict("os.environ", self._clean_env(), clear=True):
            self.execute_pilot(pilot, ["P1", "P2", "P3"])
        self.assertEqual(self.llm.chat.call_count, 8)
        codes = read_jsonl(pilot.run_dir / "codes.jsonl")
        self.assertEqual(len(codes), 6)
        self.assertTrue(all(row["code_valid"] for row in codes))

    def test_p4_direct_auto_missing_env_raises_without_mock_fallback(self):
        pilot = Pilot(
            self.root,
            self.root / "run_direct_p4",
            PilotOptions(problems=2, judge_mode="auto"),
            llm=self.llm,
        )
        with patch.dict("os.environ", self._clean_env(), clear=True):
            self.execute_pilot(pilot, ["P1", "P2", "P3"])
            with (
                patch(
                    "codegen.pilot.official_tests",
                    side_effect=lambda root, ids: {
                        ids[0]: [JudgeTest("1", "1 2\n", "3\n")]
                    },
                ),
                self.assertRaises(JudgeConfigError),
            ):
                pilot.p4()
        self.assertFalse((pilot.run_dir / "judge_results.jsonl").exists())

    def test_pipeline_with_p4_mock_missing_env_uses_mock_judge(self):
        pilot = Pilot(
            self.root,
            self.root / "run_mock",
            PilotOptions(problems=2, judge_mode="mock"),
            llm=self.llm,
        )
        with patch.dict("os.environ", self._clean_env(), clear=True):
            self.execute_pilot(pilot, ["P1", "P2", "P3", "P4"])
        judged = read_jsonl(pilot.run_dir / "judge_results.jsonl")
        self.assertEqual(len(judged), 6)
        self.assertTrue(all(row["is_mock"] is True for row in judged))
        self.assertTrue(all(row["verdict"] is None for row in judged))

    def test_cli_p4_auto_missing_env_logs_single_line_and_exits_nonzero(self):
        with (
            patch("codegen.pilot.load_dotenv"),
            patch("codegen.pilot.LLMClient.from_env") as llm_from_env,
            patch("codegen.pilot.accepted_counts") as counts_mock,
            patch.dict(
                "os.environ",
                self._clean_env(
                    OPENR1_ROOT=str(self.root), JUDGE_URL="http://secret-judge.test"
                ),
                clear=True,
            ),
            self.assertLogs("codegen.pilot", level="ERROR") as logs,
        ):
            code = main(
                ["--steps", "P1,P2,P3,P4", "--run-dir", str(self.root / "cli_fail")]
            )
        self.assertNotEqual(code, 0)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("JudgeConfigError", logs.output[0])
        self.assertIn("JUDGE_API_KEY", logs.output[0])
        self.assertNotIn("secret-judge.test", logs.output[0])
        llm_from_env.assert_not_called()
        counts_mock.assert_not_called()

    def test_pipeline_with_p4_auto_full_env_uses_http_judge(self):
        pilot = Pilot(
            self.root,
            self.root / "run_auto_real",
            PilotOptions(problems=2, judge_mode="auto"),
            llm=self.llm,
        )
        fake_response = json.dumps(
            {
                "mode": "ONLINE_JUDGE",
                "contractVersion": "1.1",
                "verdict": "AC",
                "results": [
                    {
                        "id": "1",
                        "verdict": "AC",
                        "stdout": "3\n",
                        "stderr": "",
                        "elapsedMs": 5,
                    }
                ],
            }
        ).encode("utf-8")
        with (
            patch.dict(
                "os.environ",
                self._clean_env(
                    JUDGE_URL="http://judge.test",
                    JUDGE_API_KEY="fake-key",
                    JUDGE_HOST="a6000",
                ),
                clear=True,
            ),
            patch(
                "codegen.judge.http_client.urllib.request.urlopen",
                side_effect=lambda *args, **kwargs: io.BytesIO(fake_response),
            ) as urlopen_mock,
        ):
            self.execute_pilot(pilot, ["P1", "P2", "P3", "P4"])
        self.assertEqual(urlopen_mock.call_count, 6)
        judged = read_jsonl(pilot.run_dir / "judge_results.jsonl")
        self.assertEqual(len(judged), 6)
        self.assertTrue(all(row["is_mock"] is False for row in judged))
        self.assertTrue(all(row["verdict"] == "AC" for row in judged))
        manifest = json.loads(
            (pilot.run_dir / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["judge_host"], "a6000")
        self.assertEqual(manifest["judge_contract_version"], "1.1")
        export_manifest = json.loads(
            (pilot.run_dir / "codes_export.manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(export_manifest["judge_host"], "a6000")
        self.assertEqual(export_manifest["judge_contract_version"], "1.1")
        exported = read_jsonl(pilot.run_dir / "codes_export.jsonl")
        self.assertTrue(all(len(row.keys()) == 14 for row in exported))
        self.assertTrue(all("judge_host" not in row for row in exported))

        # Resume with a different JUDGE_HOST fails before modifying artifacts.
        manifest_before = (pilot.run_dir / "manifest.json").read_bytes()
        export_before = (pilot.run_dir / "codes_export.manifest.json").read_bytes()
        resumed_other_host = Pilot(
            self.root,
            pilot.run_dir,
            PilotOptions(problems=2, judge_mode="auto"),
            llm=self.llm,
        )
        with patch.dict(
            "os.environ",
            self._clean_env(
                JUDGE_URL="http://judge.test",
                JUDGE_API_KEY="fake-key",
                JUDGE_HOST="gpu3",
            ),
            clear=True,
        ):
            with self.assertRaisesRegex(JudgeConfigError, "judge_host"):
                self.execute_pilot(resumed_other_host, ["P4"])
        self.assertEqual(
            (pilot.run_dir / "manifest.json").read_bytes(), manifest_before
        )
        self.assertEqual(
            (pilot.run_dir / "codes_export.manifest.json").read_bytes(), export_before
        )

    def test_pipeline_with_p4_real_missing_judge_host_fails_fast(self):
        run_dir = self.root / "run_missing_judge_host"
        pilot = Pilot(
            self.root,
            run_dir,
            PilotOptions(problems=2, judge_mode="auto"),
            llm=self.llm,
        )
        with patch.dict(
            "os.environ",
            self._clean_env(
                JUDGE_URL="http://judge.test",
                JUDGE_API_KEY="fake-key",
            ),
            clear=True,
        ):
            with self.assertRaisesRegex(JudgeConfigError, "JUDGE_HOST"):
                self.execute_pilot(pilot, ["P1", "P2", "P3", "P4"])
        self.assertFalse((run_dir / "manifest.json").exists())

    def test_pipeline_with_p4_real_missing_env_preserves_http_client_error(self):
        pilot = Pilot(
            self.root,
            self.root / "run_real_missing",
            PilotOptions(problems=2, judge_mode="real"),
            llm=self.llm,
        )
        with patch.dict("os.environ", self._clean_env(), clear=True):
            with self.assertRaisesRegex(
                ValueError, "JUDGE_URL and JUDGE_API_KEY must not be empty"
            ):
                self.execute_pilot(pilot, ["P1", "P2", "P3", "P4"])


class PilotProvenanceTests(unittest.TestCase):
    _STRIPPED_ENV_KEYS = PilotJudgeModeTests._STRIPPED_ENV_KEYS

    @staticmethod
    def _clean_env(**overrides: str) -> dict[str, str]:
        return PilotJudgeModeTests._clean_env(**overrides)

    @staticmethod
    def _expected_prompt_versions(prompts_dir: Path | None = None) -> dict[str, str]:
        root = prompts_dir or (REPO_ROOT / "codegen/prompts")
        mapping = {
            "P2": ("p2_approaches", "p2_approaches.txt"),
            "P3": ("p3_code", "p3_code.txt"),
            "P5": ("p5_fidelity", "p5_fidelity.txt"),
        }
        result: dict[str, str] = {}
        for step, (name, filename) in mapping.items():
            content = (root / filename).read_text(encoding="utf-8")
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
            result[step] = f"{name}@{digest}"
        return result

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.llm = Mock()
        self.llm.chat.side_effect = lambda prompt, *args: (
            json.dumps(APPROACHES)
            if "JSON ARRAY" in prompt
            else "```python\nprint(sum(map(int, input().split())))\n```"
        )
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

    def execute_pilot(self, pilot: Pilot, steps: list[str]) -> None:
        with (
            patch("codegen.pilot.accepted_counts", return_value={"s/1": 2, "s/2": 1}),
            patch(
                "codegen.pilot.iter_problems",
                return_value=iter([problem("s/1"), problem("s/2")]),
            ),
            patch(
                "codegen.pilot.official_tests",
                side_effect=lambda root, ids: {
                    ids[0]: [JudgeTest("1", "1 2\n", "3\n")]
                },
            ),
        ):
            pilot.run(steps)

    def test_serving_mode_mapping_and_helper_error_paths(self):
        self.assertEqual(
            SERVING_MODES, {"gemini": "api", "openai": "api", "ollama": "api"}
        )
        for style in ("gemini", "openai", "ollama"):
            self.assertEqual(resolve_serving_mode(style), "api")

        with self.assertRaises(ProvenanceError):
            resolve_serving_mode("local-vllm")

        self.assertEqual(
            resolve_llm_identity({}),
            ("gemma4:31b-cloud", "ollama", "ollama", "api"),
        )
        self.assertEqual(
            resolve_llm_identity(
                {"LLM_MODEL": "gemma-4-31b-it", "LLM_API_STYLE": "gemini"}
            ),
            ("gemma-4-31b-it", "gemini", "google-ai-studio", "api"),
        )
        self.assertEqual(
            resolve_llm_identity(
                {"OLLAMA_MODEL": "qwen", "OLLAMA_API_STYLE": "openai"}
            ),
            ("qwen", "openai", "openai", "api"),
        )
        with self.assertRaises(ProvenanceError):
            resolve_llm_identity({"LLM_API_STYLE": "unsupported"})
        with self.assertRaises(ProvenanceError):
            resolve_llm_identity({"LLM_MODEL": "   "})

        # +07:00 at 02:30 AM is still the previous calendar date in UTC.
        plus7_early = datetime(2026, 11, 13, 2, 30, tzinfo=timezone(timedelta(hours=7)))
        self.assertEqual(
            format_revision("gemma-4-31b-it", plus7_early), "gemma-4-31b-it@2026-11-12"
        )
        with self.assertRaises(ProvenanceError):
            format_revision("gemma-4-31b-it", datetime(2026, 11, 13, 12, 0))

        self.assertEqual(
            format_prompt_version("p2_approaches", "abc"),
            "p2_approaches@" + hashlib.sha256(b"abc").hexdigest()[:12],
        )

    def test_p2_to_p5_and_manifest_record_provenance_with_fake_clock(self):
        # 2026-11-13 02:30 +07:00 == 2026-11-12 19:30 UTC -> UTC date 2026-11-12
        def fake_clock():
            return datetime(2026, 11, 13, 2, 30, tzinfo=timezone(timedelta(hours=7)))

        expected_prompts = self._expected_prompt_versions()
        pilot = Pilot(
            self.root,
            self.root / "run_prov",
            PilotOptions(problems=2),
            llm=self.llm,
            judge=self.judge,
            clock=fake_clock,
        )
        env = self._clean_env(
            LLM_API_STYLE="gemini",
            LLM_MODEL="gemma-4-31b-it",
            GOOGLE_API_KEY="fake-key",
        )
        with patch.dict("os.environ", env, clear=True):
            self.execute_pilot(pilot, ["P1", "P2", "P3", "P4", "P5", "P6"])

        manifest = json.loads(
            (pilot.run_dir / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["model"], "gemma-4-31b-it")
        self.assertEqual(manifest["provider"], "google-ai-studio")
        self.assertEqual(manifest["model_id"], "gemma-4-31b-it")
        self.assertEqual(manifest["revision"], "gemma-4-31b-it@2026-11-12")
        self.assertEqual(manifest["serving_mode"], "api")
        self.assertEqual(manifest["prompt_version"], expected_prompts)
        self.assertIn("prompt_templates", manifest)

        p1_rows = pilot.load("P1")
        self.assertTrue(
            all(field not in row for row in p1_rows for field in PROVENANCE_FIELDS)
        )

        for step, expected_prompt in (
            ("P2", expected_prompts["P2"]),
            ("P3", expected_prompts["P3"]),
            ("P4", expected_prompts["P3"]),
            ("P5", expected_prompts["P5"]),
        ):
            rows = pilot.load(step)
            self.assertEqual(len(rows), 6, msg=f"unexpected count for {step}")
            for row in rows:
                self.assertEqual(row["model_id"], "gemma-4-31b-it")
                self.assertEqual(row["revision"], "gemma-4-31b-it@2026-11-12")
                self.assertEqual(row["serving_mode"], "api")
                self.assertEqual(row["prompt_version"], expected_prompt)
        for row in pilot.load("P3"):
            self.assertIn("prompt_sha256", row)

    def test_p4_carries_p3_provenance_even_when_env_and_date_change(self):
        def day1_clock():
            return datetime(2026, 11, 10, 10, 0, tzinfo=UTC)

        def day2_clock():
            return datetime(2026, 11, 15, 10, 0, tzinfo=UTC)

        run_dir = self.root / "run_p4_carry"
        p123 = Pilot(
            self.root,
            run_dir,
            PilotOptions(problems=2),
            llm=self.llm,
            judge=self.judge,
            clock=day1_clock,
        )
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="model-alpha"),
            clear=True,
        ):
            self.execute_pilot(p123, ["P1", "P2", "P3"])

        p4_runner = Pilot(
            self.root,
            run_dir,
            PilotOptions(problems=2),
            llm=self.llm,
            judge=self.judge,
            clock=day2_clock,
        )
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="openai", LLM_MODEL="model-beta"),
            clear=True,
        ):
            self.execute_pilot(p4_runner, ["P4"])

        expected_p3_prompt = self._expected_prompt_versions()["P3"]
        for row in p4_runner.load("P4"):
            self.assertEqual(row["model_id"], "model-alpha")
            self.assertEqual(row["revision"], "model-alpha@2026-11-10")
            self.assertEqual(row["serving_mode"], "api")
            self.assertEqual(row["prompt_version"], expected_p3_prompt)

    def test_prompt_version_changes_when_template_content_changes(self):
        custom_prompts = self.root / "prompts"
        shutil.copytree(REPO_ROOT / "codegen/prompts", custom_prompts)
        p3_path = custom_prompts / "p3_code.txt"
        original_p3_text = p3_path.read_text(encoding="utf-8")
        p3_path.write_text(
            original_p3_text + "\nKeep standard library only.",
            encoding="utf-8",
            newline="\n",
        )
        expected_custom = self._expected_prompt_versions(custom_prompts)
        expected_default = self._expected_prompt_versions()
        self.assertNotEqual(expected_custom["P3"], expected_default["P3"])
        self.assertEqual(expected_custom["P2"], expected_default["P2"])
        self.assertEqual(expected_custom["P5"], expected_default["P5"])

        pilot = Pilot(
            self.root,
            self.root / "run_custom_prompt",
            PilotOptions(problems=2),
            llm=self.llm,
            judge=self.judge,
            clock=lambda: datetime(2026, 11, 13, 0, 0, tzinfo=UTC),
            prompts_dir=custom_prompts,
        )
        with patch.dict("os.environ", self._clean_env(), clear=True):
            self.execute_pilot(pilot, ["P1", "P2", "P3", "P4", "P5"])

        manifest = json.loads(
            (pilot.run_dir / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["prompt_version"], expected_custom)
        self.assertTrue(
            all(
                row["prompt_version"] == expected_custom["P3"]
                for row in pilot.load("P3")
            )
        )
        self.assertTrue(
            all(
                row["prompt_version"] == expected_custom["P3"]
                for row in pilot.load("P4")
            )
        )
        self.assertTrue(
            all(
                row["prompt_version"] == expected_custom["P2"]
                for row in pilot.load("P2")
            )
        )
        self.assertTrue(
            all(
                row["prompt_version"] == expected_custom["P5"]
                for row in pilot.load("P5")
            )
        )

    def test_resume_preserves_legacy_records_without_backfilling(self):
        run_dir = self.root / "run_legacy_resume"

        def clock_new():
            return datetime(2026, 11, 13, 8, 0, tzinfo=UTC)

        p1_only = Pilot(
            self.root,
            run_dir,
            PilotOptions(problems=2),
            llm=self.llm,
            judge=self.judge,
            clock=clock_new,
        )
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="model-new"),
            clear=True,
        ):
            with (
                patch(
                    "codegen.pilot.accepted_counts", return_value={"s/1": 2, "s/2": 1}
                ),
                patch(
                    "codegen.pilot.iter_problems",
                    return_value=iter([problem("s/1"), problem("s/2")]),
                ),
            ):
                p1_only.run(["P1"])

        # Seed a legacy approaches.jsonl: s/1 valid without provenance; s/2 failed without provenance.
        legacy_p2 = [
            {
                "problem_id": "s/1",
                "approach_id": f"A{i}",
                "json_valid": True,
                "parse_error": None,
                "approach": item,
            }
            for i, item in enumerate(APPROACHES, 1)
        ] + [
            {
                "problem_id": "s/2",
                "approach_id": f"A{i}",
                "json_valid": False,
                "parse_error": "RuntimeError: old failure",
                "approach": None,
            }
            for i in range(1, 4)
        ]
        write_jsonl(run_dir / "approaches.jsonl", legacy_p2)

        resumed_p2 = Pilot(
            self.root,
            run_dir,
            PilotOptions(problems=2, resume_p2=True),
            llm=self.llm,
            judge=self.judge,
            clock=clock_new,
        )
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="model-new"),
            clear=True,
        ):
            self.execute_pilot(resumed_p2, ["P1", "P2"])

        p2_rows = resumed_p2.load("P2")
        s1_p2 = [row for row in p2_rows if row["problem_id"] == "s/1"]
        s2_p2 = [row for row in p2_rows if row["problem_id"] == "s/2"]
        self.assertEqual(len(s1_p2), 3)
        self.assertEqual(len(s2_p2), 3)
        self.assertTrue(
            all(field not in row for row in s1_p2 for field in PROVENANCE_FIELDS)
        )
        self.assertTrue(all(row["revision"] == "model-new@2026-11-13" for row in s2_p2))

        # Seed legacy P3 and P5 records for s/1 A1 (valid, no provenance) and s/1 A2 (failed).
        sample_source = "print(sum(map(int, input().split())))\n"
        sample_source_sha = hashlib.sha256(sample_source.encode()).hexdigest()
        sample_prompt = resumed_p2.prompt(
            "P3",
            PROBLEM=resumed_p2.problem_text(problem("s/1")),
            APPROACH=json.dumps(APPROACHES[0], ensure_ascii=False),
        )
        sample_prompt_sha = hashlib.sha256(sample_prompt.encode()).hexdigest()
        write_jsonl(
            run_dir / "codes.jsonl",
            [
                {
                    "problem_id": "s/1",
                    "approach_id": "A1",
                    "code_valid": True,
                    "source": sample_source,
                    "code_error": None,
                    "source_sha256": sample_source_sha,
                    "prompt_sha256": sample_prompt_sha,
                },
                {
                    "problem_id": "s/1",
                    "approach_id": "A2",
                    "code_valid": False,
                    "source": None,
                    "code_error": "RuntimeError: old p3 error",
                },
            ],
        )
        write_jsonl(
            run_dir / "fidelity.jsonl",
            [
                {
                    "problem_id": "s/1",
                    "approach_id": "A1",
                    "inferred_at": "2026-10-28T00:00:00+07:00",
                    "source_sha256": sample_source_sha,
                    "inference_valid": True,
                    "inferred": {
                        "requiredConcepts": ["single-loop"],
                        "unmappedConcepts": [],
                        "timeTypical": "O(n)",
                        "timeWorst": "O(n)",
                    },
                    "declared": {
                        key: APPROACHES[0][key]
                        for key in (
                            "requiredConcepts",
                            "unmappedConcepts",
                            "timeTypical",
                            "timeWorst",
                        )
                    },
                    "normalized_concepts": ["single-loop"],
                    "concept_comparison": "exact-id-set",
                    "normalized_time_typical": "n",
                    "concept_jaccard": 1.0,
                    "concept_match": True,
                    "complexity_match": True,
                    "error": None,
                },
                {
                    "problem_id": "s/1",
                    "approach_id": "A2",
                    "inferred_at": "2026-10-28T00:00:00+07:00",
                    "source_sha256": None,
                    "inference_valid": False,
                    "error": "RuntimeError: old p5 error",
                },
            ],
        )

        retry_pilot = Pilot(
            self.root,
            run_dir,
            PilotOptions(problems=2, retry_failed=True),
            llm=self.llm,
            judge=self.judge,
            clock=clock_new,
        )
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="model-new"),
            clear=True,
        ):
            self.execute_pilot(retry_pilot, ["P3", "P4", "P5"])

        p3_by_key = {
            (r["problem_id"], r["approach_id"]): r for r in retry_pilot.load("P3")
        }
        p4_by_key = {
            (r["problem_id"], r["approach_id"]): r for r in retry_pilot.load("P4")
        }
        p5_by_key = {
            (r["problem_id"], r["approach_id"]): r for r in retry_pilot.load("P5")
        }

        for field in PROVENANCE_FIELDS:
            self.assertNotIn(field, p3_by_key[("s/1", "A1")])
            self.assertNotIn(field, p4_by_key[("s/1", "A1")])
            self.assertNotIn(field, p5_by_key[("s/1", "A1")])

        for key in (("s/1", "A2"), ("s/2", "A1")):
            self.assertEqual(p3_by_key[key]["revision"], "model-new@2026-11-13")
            self.assertEqual(p4_by_key[key]["revision"], "model-new@2026-11-13")
            self.assertEqual(p5_by_key[key]["revision"], "model-new@2026-11-13")

    def test_resume_preserves_existing_cached_provenance_and_revision(self):
        run_dir = self.root / "run_cached_revision"

        def day1():
            return datetime(2026, 11, 10, 12, 0, tzinfo=UTC)

        def day2():
            return datetime(2026, 11, 14, 12, 0, tzinfo=UTC)

        pilot_day1 = Pilot(
            self.root,
            run_dir,
            PilotOptions(problems=2),
            llm=self.llm,
            judge=self.judge,
            clock=day1,
        )
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="model-v1"),
            clear=True,
        ):
            self.execute_pilot(pilot_day1, ["P1", "P2", "P3", "P5"])

        # Mark s/2 in P2 failed and one P3/P5 record failed so day2 retries only those.
        p2_rows = pilot_day1.load("P2")
        for row in p2_rows:
            if row["problem_id"] == "s/2":
                row["json_valid"] = False
                row["approach"] = None
        write_jsonl(run_dir / "approaches.jsonl", p2_rows)

        p3_rows = pilot_day1.load("P3")
        p3_rows[0]["code_valid"] = False
        p3_rows[0]["source"] = None
        write_jsonl(run_dir / "codes.jsonl", p3_rows)

        p5_rows = pilot_day1.load("P5")
        p5_rows[1]["inference_valid"] = False
        write_jsonl(run_dir / "fidelity.jsonl", p5_rows)

        day2_llm = Mock()
        day2_llm.chat.side_effect = lambda prompt, *args: (
            json.dumps(APPROACHES)
            if "JSON ARRAY" in prompt
            else "```python\nprint(42)\n```"
        )
        day2_llm.chat_json.return_value = self.llm.chat_json.return_value

        pilot_day2 = Pilot(
            self.root,
            run_dir,
            PilotOptions(problems=2, resume_p2=True, retry_failed=True),
            llm=day2_llm,
            judge=self.judge,
            clock=day2,
        )
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="openai", LLM_MODEL="model-v2"),
            clear=True,
        ):
            before = (run_dir / "manifest.json").read_bytes()
            with self.assertRaises(ProvenanceError):
                self.execute_pilot(pilot_day2, ["P2", "P3", "P4", "P5"])
            self.assertEqual((run_dir / "manifest.json").read_bytes(), before)
            day2_llm.chat.assert_not_called()
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="model-v1"),
            clear=True,
        ):
            self.execute_pilot(pilot_day2, ["P2", "P3", "P4", "P5"])

        p2_after = pilot_day2.load("P2")
        self.assertTrue(
            all(
                row["model_id"] == "model-v1"
                and row["revision"] == "model-v1@2026-11-10"
                for row in p2_after
                if row["problem_id"] == "s/1"
            )
        )
        self.assertTrue(
            all(
                row["model_id"] == "model-v1"
                and row["revision"] == "model-v1@2026-11-14"
                for row in p2_after
                if row["problem_id"] == "s/2"
            )
        )

        # In P3: s/1 A1 was marked code_valid=False (retried -> day2); s/1 A2 kept cache (day1);
        # s/2 * had approach unchanged -> P3 prompt_sha256 still matches -> kept cache (day1).
        p3_after = {
            (r["problem_id"], r["approach_id"]): r for r in pilot_day2.load("P3")
        }
        self.assertEqual(p3_after[("s/1", "A1")]["revision"], "model-v1@2026-11-14")
        self.assertEqual(p3_after[("s/1", "A2")]["revision"], "model-v1@2026-11-10")
        self.assertEqual(p3_after[("s/2", "A1")]["revision"], "model-v1@2026-11-10")

        p4_after = {
            (r["problem_id"], r["approach_id"]): r for r in pilot_day2.load("P4")
        }
        self.assertEqual(p4_after[("s/1", "A1")]["revision"], "model-v1@2026-11-14")
        self.assertEqual(p4_after[("s/1", "A2")]["revision"], "model-v1@2026-11-10")

        p5_after = {
            (r["problem_id"], r["approach_id"]): r for r in pilot_day2.load("P5")
        }
        self.assertEqual(p5_after[("s/1", "A1")]["revision"], "model-v1@2026-11-14")
        self.assertEqual(p5_after[("s/1", "A2")]["revision"], "model-v1@2026-11-14")
        self.assertEqual(p5_after[("s/1", "A3")]["revision"], "model-v1@2026-11-10")

    def test_failed_records_include_provenance_and_bad_clock_or_style_raises(self):
        def fake_clock():
            return datetime(2026, 11, 13, 0, 0, tzinfo=UTC)

        self.llm.chat.side_effect = [
            RuntimeError("synthetic p2 error"),
            json.dumps(APPROACHES),
            "no python code fence",
            "```python\nprint(1)\n```",
            "```python\nprint(2)\n```",
        ]
        self.llm.chat_json.side_effect = [
            RuntimeError("synthetic p5 error"),
            {
                "requiredConcepts": ["single-loop"],
                "unmappedConcepts": [],
                "timeTypical": "O(n)",
                "timeWorst": "O(n)",
            },
        ]
        pilot = Pilot(
            self.root,
            self.root / "run_failures",
            PilotOptions(problems=2),
            llm=self.llm,
            judge=self.judge,
            clock=fake_clock,
        )
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="m-fail"),
            clear=True,
        ):
            self.execute_pilot(pilot, ["P1", "P2", "P3", "P4", "P5"])

        expected_prompts = self._expected_prompt_versions()
        p2_failed = [row for row in pilot.load("P2") if not row["json_valid"]]
        self.assertEqual(len(p2_failed), 3)
        self.assertTrue(
            all(
                row["model_id"] == "m-fail"
                and row["revision"] == "m-fail@2026-11-13"
                and row["serving_mode"] == "api"
                and row["prompt_version"] == expected_prompts["P2"]
                for row in p2_failed
            )
        )
        p3_failed = [row for row in pilot.load("P3") if not row["code_valid"]]
        self.assertEqual(len(p3_failed), 1)
        self.assertEqual(p3_failed[0]["prompt_version"], expected_prompts["P3"])
        p4_for_failed = [
            row
            for row in pilot.load("P4")
            if (row["problem_id"], row["approach_id"])
            == (p3_failed[0]["problem_id"], p3_failed[0]["approach_id"])
        ]
        self.assertEqual(p4_for_failed[0]["prompt_version"], expected_prompts["P3"])
        p5_failed = [row for row in pilot.load("P5") if not row["inference_valid"]]
        self.assertEqual(len(p5_failed), 1)
        self.assertEqual(p5_failed[0]["prompt_version"], expected_prompts["P5"])

        # Error paths: invalid api_style fails fast before manifest or LLM calls.
        bad_style_pilot = Pilot(
            self.root,
            self.root / "run_bad_style",
            PilotOptions(problems=2),
            llm=Mock(),
            judge=self.judge,
            clock=fake_clock,
        )
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="unknown-backend"),
            clear=True,
        ):
            with self.assertRaises(ProvenanceError):
                self.execute_pilot(bad_style_pilot, ["P1", "P2"])
        self.assertFalse((bad_style_pilot.run_dir / "manifest.json").exists())

        # Error path: naive clock raises ProvenanceError instead of being swallowed.
        naive_pilot = Pilot(
            self.root,
            self.root / "run_naive_clock",
            PilotOptions(problems=2),
            llm=Mock(),
            judge=self.judge,
            clock=lambda: datetime(2026, 11, 13, 0, 0),
        )
        with patch.dict("os.environ", self._clean_env(), clear=True):
            with self.assertRaises(ProvenanceError):
                self.execute_pilot(naive_pilot, ["P1", "P2"])
            self.assertFalse((naive_pilot.run_dir / "manifest.json").exists())
            write_jsonl(naive_pilot.run_dir / "pilot_problems.jsonl", [problem("s/1")])
            with self.assertRaises(ProvenanceError):
                naive_pilot.p2()

    def test_snapshot_compatibility_after_stripping_new_fields(self):
        run_dir = self.root / "run_snapshot"
        pilot = Pilot(
            self.root,
            run_dir,
            PilotOptions(problems=2),
            llm=self.llm,
            judge=self.judge,
            clock=lambda: datetime(2026, 11, 13, 0, 0, tzinfo=UTC),
        )
        with (
            patch.dict("os.environ", self._clean_env(), clear=True),
            patch("codegen.pilot.now", return_value="2026-11-13T00:00:00+07:00"),
            patch("codegen.pilot.time.monotonic", return_value=10.0),
        ):
            self.execute_pilot(pilot, ["P1", "P2", "P3", "P4", "P5", "P6"])

        def strip(row):
            return {k: v for k, v in row.items() if k not in PROVENANCE_FIELDS}

        manifest = strip(
            json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        )
        self.assertEqual(
            list(manifest.keys()),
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
        self.assertEqual(manifest["model"], "gemma4:31b-cloud")
        self.assertEqual(manifest["provider"], "ollama")
        self.assertEqual(
            [list(strip(r).keys()) for r in pilot.load("P2")],
            [["problem_id", "approach_id", "json_valid", "parse_error", "approach"]]
            * 6,
        )
        self.assertEqual(
            [list(strip(r).keys()) for r in pilot.load("P3")],
            [
                [
                    "problem_id",
                    "approach_id",
                    "code_valid",
                    "source",
                    "code_error",
                    "source_sha256",
                    "prompt_sha256",
                ]
            ]
            * 6,
        )
        self.assertEqual(
            [list(strip(r).keys()) for r in pilot.load("P4")],
            [
                [
                    "problem_id",
                    "approach_id",
                    "judged_at",
                    "source_sha256",
                    "verdict",
                    "counts",
                    "results",
                    "is_mock",
                    "error",
                ]
            ]
            * 6,
        )
        self.assertEqual(
            [list(strip(r).keys()) for r in pilot.load("P5")],
            [
                [
                    "problem_id",
                    "approach_id",
                    "inferred_at",
                    "source_sha256",
                    "inference_valid",
                    "inferred",
                    "declared",
                    "normalized_concepts",
                    "concept_comparison",
                    "normalized_time_typical",
                    "concept_jaccard",
                    "concept_match",
                    "complexity_match",
                    "error",
                ]
            ]
            * 6,
        )

    def test_p3_resume_prompt_sha256_and_legacy_raw_matching_preserved(self):
        run_dir = self.root / "run_legacy_raw"

        def clock_day():
            return datetime(2026, 11, 13, 0, 0, tzinfo=UTC)

        pilot = Pilot(
            self.root,
            run_dir,
            PilotOptions(problems=1, retry_failed=True),
            llm=self.llm,
            judge=self.judge,
            clock=clock_day,
        )
        with patch.dict("os.environ", self._clean_env(), clear=True):
            with (
                patch("codegen.pilot.accepted_counts", return_value={"s/1": 2}),
                patch(
                    "codegen.pilot.iter_problems",
                    return_value=iter([problem("s/1")]),
                ),
            ):
                pilot.run(["P1"])
        write_jsonl(
            run_dir / "approaches.jsonl",
            [
                {
                    "problem_id": "s/1",
                    "approach_id": f"A{i}",
                    "json_valid": True,
                    "parse_error": None,
                    "approach": item,
                }
                for i, item in enumerate(APPROACHES, 1)
            ],
        )
        sample_source = "print(1)\n"
        sample_sha = hashlib.sha256(sample_source.encode()).hexdigest()
        # A1: legacy record without prompt_sha256, matched via raw request JSON.
        prompt_a1 = pilot.prompt(
            "P3",
            PROBLEM=pilot.problem_text(problem("s/1")),
            APPROACH=json.dumps(APPROACHES[0], ensure_ascii=False),
        )
        raw_dir = run_dir / "raw" / "P3" / "s_1" / "A1"
        raw_dir.mkdir(parents=True)
        (raw_dir / "req.request.json").write_text(
            json.dumps({"contents": [{"parts": [{"text": prompt_a1}]}]}),
            encoding="utf-8",
        )
        # A2: cached record with mismatched prompt_sha256 -> must regenerate with new provenance.
        write_jsonl(
            run_dir / "codes.jsonl",
            [
                {
                    "problem_id": "s/1",
                    "approach_id": "A1",
                    "code_valid": True,
                    "source": sample_source,
                    "code_error": None,
                    "source_sha256": sample_sha,
                },
                {
                    "problem_id": "s/1",
                    "approach_id": "A2",
                    "code_valid": True,
                    "source": sample_source,
                    "code_error": None,
                    "source_sha256": sample_sha,
                    "prompt_sha256": "outdated-hash",
                    "model_id": "old-model",
                    "revision": "old-model@2026-10-28",
                    "serving_mode": "api",
                    "prompt_version": "p3_code@old",
                },
            ],
        )
        self.llm.reset_mock()
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="new-model"),
            clear=True,
        ):
            pilot.p3()
        # A1 reused via legacy raw request match (1 call skipped); A2 & A3 generated (2 calls).
        self.assertEqual(self.llm.chat.call_count, 2)
        p3_by_aid = {r["approach_id"]: r for r in pilot.load("P3")}
        self.assertEqual(
            p3_by_aid["A1"]["prompt_sha256"],
            hashlib.sha256(prompt_a1.encode()).hexdigest(),
        )
        for field in PROVENANCE_FIELDS:
            self.assertNotIn(field, p3_by_aid["A1"])
        self.assertEqual(p3_by_aid["A2"]["model_id"], "new-model")
        self.assertEqual(p3_by_aid["A2"]["revision"], "new-model@2026-11-13")
        self.assertEqual(p3_by_aid["A3"]["model_id"], "new-model")

    def test_vllm_provenance_and_unknown_provider_rejection(self):
        # 2a: vllm -> self-hosted-vllm; unknown provider -> ProvenanceError; api providers preserved.
        for provider_name, expected_mode in (
            ("vllm", "self-hosted-vllm"),
            ("gemini", "api"),
            ("groq", "api"),
            ("openai", "api"),
        ):
            with self.subTest(provider=provider_name):
                _, _, resolved_prov, serving = resolve_llm_identity(
                    {
                        "LLM_MODEL": "m-test",
                        "LLM_API_STYLE": "openai",
                        "LLM_PROVIDER": provider_name,
                    }
                )
                self.assertEqual(resolved_prov, provider_name)
                self.assertEqual(serving, expected_mode)

        with self.assertRaises(ProvenanceError):
            resolve_llm_identity(
                {
                    "LLM_MODEL": "m-test",
                    "LLM_API_STYLE": "openai",
                    "LLM_PROVIDER": "unknown-provider",
                }
            )

        # 2b/2c: vllm requires LLM_MODEL_REVISION and LLM_QUANTIZATION.
        for missing_key in ("LLM_MODEL_REVISION", "LLM_QUANTIZATION"):
            with self.subTest(missing=missing_key):
                env = self._clean_env(
                    LLM_PROVIDER="vllm",
                    LLM_API_STYLE="openai",
                    LLM_MODEL="Qwen/Qwen2.5-Coder-32B-Instruct",
                    LLM_URL="http://127.0.0.1:8000",
                    LLM_MODEL_REVISION="commitsha123",
                    LLM_QUANTIZATION="awq",
                )
                env.pop(missing_key)
                pilot_bad = Pilot(
                    self.root,
                    self.root / f"run_missing_{missing_key}",
                    PilotOptions(problems=1, judge_mode="mock"),
                    llm=Mock(),
                    judge=self.judge,
                )
                with patch.dict("os.environ", env, clear=True):
                    with self.assertRaises(ProvenanceError):
                        self.execute_pilot(pilot_bad, ["P1", "P2"])
                self.assertFalse((pilot_bad.run_dir / "manifest.json").exists())

        # Valid vllm provenance writes quantization, revision, serving_mode, and omits URL/key.
        run_dir = self.root / "run_vllm_ok"
        vllm_pilot = Pilot(
            self.root,
            run_dir,
            PilotOptions(problems=1, judge_mode="mock", temperature=0.3, seed=99),
            llm=self.llm,
            judge=self.judge,
        )
        vllm_env = self._clean_env(
            LLM_PROVIDER="vllm",
            LLM_API_STYLE="openai",
            LLM_MODEL="Qwen/Qwen2.5-Coder-32B-Instruct",
            LLM_MODEL_REVISION="hfcommit456",
            LLM_QUANTIZATION="awq",
            LLM_URL="http://secret-vllm.internal:8000",
            LLM_API_KEY_ENV="VLLM_SECRET",
            VLLM_SECRET="super-secret-token-value",
            LLM_MAX_OUTPUT_TOKENS="4096",
        )
        with patch.dict("os.environ", vllm_env, clear=True):
            self.execute_pilot(vllm_pilot, ["P1", "P2", "P3"])

        raw_manifest = (run_dir / "manifest.json").read_text(encoding="utf-8")
        self.assertNotIn("http://secret-vllm.internal:8000", raw_manifest)
        self.assertNotIn("secret-vllm.internal", raw_manifest)
        self.assertNotIn("super-secret-token-value", raw_manifest)
        manifest = json.loads(raw_manifest)
        self.assertEqual(manifest["provider"], "vllm")
        self.assertEqual(manifest["model"], "Qwen/Qwen2.5-Coder-32B-Instruct")
        self.assertEqual(manifest["serving_mode"], "self-hosted-vllm")
        self.assertEqual(
            manifest["revision"], "Qwen/Qwen2.5-Coder-32B-Instruct@hfcommit456"
        )
        self.assertEqual(manifest["quantization"], "awq")
        self.assertEqual(manifest["max_output_tokens"], 4096)
        self.assertEqual(manifest["temperature"], 0.3)
        self.assertEqual(manifest["seed"], 99)

        # Resume rejects changed quantization or model_revision without modifying manifest.
        before = (run_dir / "manifest.json").read_bytes()
        for changed in (
            {"LLM_QUANTIZATION": "fp8"},
            {"LLM_MODEL_REVISION": "othercommit"},
        ):
            with self.subTest(changed=changed):
                with patch.dict("os.environ", {**vllm_env, **changed}, clear=True):
                    with self.assertRaises(ProvenanceError):
                        self.execute_pilot(vllm_pilot, ["P3"])
                self.assertEqual((run_dir / "manifest.json").read_bytes(), before)

    def test_p4_judge_input_invalid_continues_and_judge_error_stops(self):
        run_dir = self.root / "run_p4_invalid_input"
        self.llm.chat.side_effect = [
            json.dumps(APPROACHES),
            json.dumps(APPROACHES),
            "```python\nprint(1)\n```",
            "```python\nprint(2)\n```",
            "```python\nprint(3)\n```",
            "```python\nprint(4)\n```",
            "```python\nprint(5)\n```",
            "```python\nprint(6)\n```",
        ]

        def eval_side_effect(source, language, tests, time_limit_ms, memory_limit_mb):
            if any(t.id == "bad" for t in tests):
                raise ValueError(
                    "Test input/output must be strings of at most 1000000 characters"
                )
            return summarize([CaseResult("1", "AC", "1\n", "", 2)])

        judge = Mock()
        judge.evaluate.side_effect = eval_side_effect
        pilot = Pilot(
            self.root,
            run_dir,
            PilotOptions(problems=2),
            llm=self.llm,
            judge=judge,
        )
        with (
            patch.dict(
                "os.environ",
                self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it"),
                clear=True,
            ),
            patch("codegen.pilot.accepted_counts", return_value={"s/1": 2, "s/2": 1}),
            patch(
                "codegen.pilot.iter_problems",
                return_value=iter([problem("s/1"), problem("s/2")]),
            ),
            patch(
                "codegen.pilot.official_tests",
                side_effect=lambda root, ids: {
                    ids[0]: [JudgeTest("bad" if ids[0] == "s/1" else "1", "1\n", "1\n")]
                },
            ),
        ):
            pilot.run(["P1", "P2", "P3", "P4"])

        p4_rows = pilot.load("P4")
        self.assertEqual(len(p4_rows), 6)
        s1_rows = [r for r in p4_rows if r["problem_id"] == "s/1"]
        s2_rows = [r for r in p4_rows if r["problem_id"] == "s/2"]
        expected_zero = {
            "AC": 0,
            "WA": 0,
            "CE": 0,
            "RE": 0,
            "TLE": 0,
            "MLE": 0,
            "OLE": 0,
        }
        self.assertTrue(all(r["error"] == "judge_input_invalid" for r in s1_rows))
        self.assertTrue(all(r["counts"] == expected_zero for r in s1_rows))
        self.assertTrue(all(r["verdict"] is None for r in s1_rows))
        self.assertTrue(
            all(r["error"] is None and r["verdict"] == "AC" for r in s2_rows)
        )

        # JudgeError (e.g. HTTP 503/422/network) still aborts P4 cleanly.
        from codegen.judge.http_client import JudgeError

        judge.evaluate.side_effect = JudgeError("Judge HTTP 503")
        with (
            patch.dict(
                "os.environ",
                self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it"),
                clear=True,
            ),
            patch(
                "codegen.pilot.official_tests",
                side_effect=lambda root, ids: {ids[0]: [JudgeTest("1", "1\n", "1\n")]},
            ),
        ):
            with self.assertRaises(JudgeError):
                pilot.p4()
        aborted_rows = pilot.load("P4")
        self.assertEqual(len(aborted_rows), 6)
        self.assertEqual(aborted_rows[0]["problem_id"], "s/1")
        self.assertEqual(aborted_rows[0]["counts"], expected_zero)
        self.assertIn("JudgeError", aborted_rows[0]["error"])
        self.assertTrue(
            all(
                r["error"] is None and r["verdict"] == "AC"
                for r in aborted_rows
                if r["problem_id"] == "s/2"
            )
        )

    def test_p4_resume_skips_valid_verdict_with_matching_source_sha256(self):
        run_dir = self.root / "run_p4_resume_sha"
        self.llm.chat.side_effect = [
            json.dumps(APPROACHES),
            json.dumps(APPROACHES),
            *[f"```python\nprint({i})\n```" for i in range(1, 7)],
        ]
        day1 = datetime(2026, 11, 13, 1, 0, tzinfo=UTC)
        day2 = datetime(2026, 11, 14, 1, 0, tzinfo=UTC)
        now_box = ["2026-11-13T01:00:00+00:00"]

        calls_round1: list[str] = []

        def judge_round1(source, language, tests, time_limit_ms, memory_limit_mb):
            calls_round1.append(source)
            if "print(2)" in source:
                raise ValueError(
                    "Test input/output must be strings of at most 16777216 bytes"
                )
            return summarize([CaseResult("1", "WA", "0\n", "", 2)])

        judge1 = Mock()
        judge1.evaluate.side_effect = judge_round1
        pilot1 = Pilot(
            self.root,
            run_dir,
            PilotOptions(problems=2),
            llm=self.llm,
            judge=judge1,
            clock=lambda: day1,
        )
        with (
            patch.dict(
                "os.environ",
                self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it"),
                clear=True,
            ),
            patch("codegen.pilot.now", side_effect=lambda: now_box[0]),
            patch("codegen.pilot.accepted_counts", return_value={"s/1": 2, "s/2": 1}),
            patch(
                "codegen.pilot.iter_problems",
                return_value=iter([problem("s/1"), problem("s/2")]),
            ),
            patch(
                "codegen.pilot.official_tests",
                side_effect=lambda root, ids: {ids[0]: [JudgeTest("1", "1\n", "1\n")]},
            ),
        ):
            pilot1.run(["P1", "P2", "P3", "P4"])

        self.assertEqual(len(calls_round1), 6)
        p4_before = pilot1.load("P4")
        self.assertEqual(p4_before[1]["error"], "judge_input_invalid")
        self.assertIsNone(p4_before[1]["verdict"])

        # Modify code/source_sha256 for (s/2, A1) in P3, and verify legacy/mock rows
        # without valid real verdict or matching sha256 are also re-judged.
        p3_rows = pilot1.load("P3")
        for row in p3_rows:
            if row["problem_id"] == "s/2" and row["approach_id"] == "A1":
                new_source = "print(400)\n"
                row["source"] = new_source
                row["source_sha256"] = hashlib.sha256(
                    new_source.encode("utf-8")
                ).hexdigest()
        write_jsonl(run_dir / "codes.jsonl", p3_rows)
        # Mark (s/1, A3) as is_mock=True on disk to verify mock records are never reused.
        p4_before[2]["is_mock"] = True
        write_jsonl(run_dir / "judge_results.jsonl", p4_before)

        now_box[0] = "2026-11-14T01:00:00+00:00"
        calls_round2: list[str] = []

        def judge_round2(source, language, tests, time_limit_ms, memory_limit_mb):
            calls_round2.append(source)
            return summarize([CaseResult("1", "AC", "1\n", "", 3)])

        judge2 = Mock()
        judge2.evaluate.side_effect = judge_round2
        pilot2 = Pilot(
            self.root,
            run_dir,
            PilotOptions(problems=2),
            llm=self.llm,
            judge=judge2,
            clock=lambda: day2,
        )
        with (
            patch.dict(
                "os.environ",
                self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it"),
                clear=True,
            ),
            patch("codegen.pilot.now", side_effect=lambda: now_box[0]),
            patch(
                "codegen.pilot.official_tests",
                side_effect=lambda root, ids: {ids[0]: [JudgeTest("1", "1\n", "1\n")]},
            ),
        ):
            pilot2.p4()

        # Re-judged only (s/1, A2) [prev error], (s/1, A3) [is_mock=True], (s/2, A1) [new sha256].
        self.assertEqual(
            [src.strip() for src in calls_round2],
            ["print(2)", "print(3)", "print(400)"],
        )
        p4_after = {(r["problem_id"], r["approach_id"]): r for r in pilot2.load("P4")}
        self.assertEqual(len(p4_after), 6)
        self.assertEqual(p4_after[("s/1", "A1")]["verdict"], "WA")
        self.assertEqual(
            p4_after[("s/1", "A1")]["judged_at"], "2026-11-13T01:00:00+00:00"
        )
        self.assertEqual(p4_after[("s/2", "A2")]["verdict"], "WA")
        self.assertEqual(
            p4_after[("s/2", "A2")]["judged_at"], "2026-11-13T01:00:00+00:00"
        )
        for key in (("s/1", "A2"), ("s/1", "A3"), ("s/2", "A1")):
            self.assertEqual(p4_after[key]["verdict"], "AC")
            self.assertIsNone(p4_after[key]["error"])
            self.assertEqual(p4_after[key]["judged_at"], "2026-11-14T01:00:00+00:00")

    def test_p4_checkpoints_per_record_on_judge_down_and_resumes_cleanly(self):
        from codegen.judge.http_client import JudgeError

        run_dir = self.root / "run_p4_checkpoint_resume"
        self.llm.chat.side_effect = [
            json.dumps(APPROACHES),
            json.dumps(APPROACHES),
            *[f"```python\nprint({i})\n```" for i in range(1, 7)],
        ]
        saw_files_during_run: list[int] = []

        def judge_flaky(source, language, tests, time_limit_ms, memory_limit_mb):
            if (run_dir / "judge_results.jsonl").exists():
                saw_files_during_run.append(
                    len(read_jsonl(run_dir / "judge_results.jsonl"))
                )
            else:
                saw_files_during_run.append(0)
            if "print(4)" in source:
                raise JudgeError("Judge connection refused")
            return summarize([CaseResult("1", "AC", "1\n", "", 2)])

        flaky_judge = Mock()
        flaky_judge.evaluate.side_effect = judge_flaky
        pilot = Pilot(
            self.root,
            run_dir,
            PilotOptions(problems=2),
            llm=self.llm,
            judge=flaky_judge,
        )
        with (
            patch.dict(
                "os.environ",
                self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it"),
                clear=True,
            ),
            patch("codegen.pilot.accepted_counts", return_value={"s/1": 2, "s/2": 1}),
            patch(
                "codegen.pilot.iter_problems",
                return_value=iter([problem("s/1"), problem("s/2")]),
            ),
            patch(
                "codegen.pilot.official_tests",
                side_effect=lambda root, ids: {ids[0]: [JudgeTest("1", "1\n", "1\n")]},
            ),
        ):
            with self.assertRaises(JudgeError):
                pilot.run(["P1", "P2", "P3", "P4"])

        # Each record was written atomically right after completion.
        self.assertEqual(saw_files_during_run, [0, 1, 2, 3])
        self.assertFalse((run_dir / "judge_results.jsonl.tmp").exists())
        checkpointed = read_jsonl(run_dir / "judge_results.jsonl")
        self.assertEqual(len(checkpointed), 4)
        self.assertTrue(
            all(r["verdict"] == "AC" and r["error"] is None for r in checkpointed[:3])
        )
        self.assertIsNone(checkpointed[3]["verdict"])
        self.assertIn("JudgeError", checkpointed[3]["error"])

        # Resume after judge recovers: only remaining 3 records are evaluated.
        healthy_calls: list[str] = []

        def judge_healthy(source, language, tests, time_limit_ms, memory_limit_mb):
            healthy_calls.append(source.strip())
            return summarize([CaseResult("1", "AC", "1\n", "", 4)])

        healthy_judge = Mock()
        healthy_judge.evaluate.side_effect = judge_healthy
        resumed = Pilot(
            self.root,
            run_dir,
            PilotOptions(problems=2),
            llm=self.llm,
            judge=healthy_judge,
        )
        with (
            patch.dict(
                "os.environ",
                self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it"),
                clear=True,
            ),
            patch(
                "codegen.pilot.official_tests",
                side_effect=lambda root, ids: {ids[0]: [JudgeTest("1", "1\n", "1\n")]},
            ),
        ):
            resumed.p4()

        self.assertEqual(healthy_calls, ["print(4)", "print(5)", "print(6)"])
        final_rows = resumed.load("P4")
        self.assertEqual(len(final_rows), 6)
        self.assertTrue(
            all(r["verdict"] == "AC" and r["error"] is None for r in final_rows)
        )

    def test_p2_llm_json_mode_off_vs_schema_payload_manifest_and_resume(self):
        from codegen.llm.client import LLMClient
        from config.settings import SettingsError

        base_openai_env = self._clean_env(
            LLM_URL="http://vllm.test/v1",
            LLM_API_STYLE="openai",
            LLM_PROVIDER="vllm",
            LLM_MODEL="google/gemma-4-31B-it",
            LLM_MODEL_REVISION="0def573f1183891a2c86e0261db7291dd1545400",
            LLM_QUANTIZATION="fp8-w8a16-marlin",
            LLM_MAX_OUTPUT_TOKENS="8192",
        )

        # 1. LLM_JSON_MODE=schema with gemini raises SettingsError before writing manifest.
        bad_run = self.root / "run_json_mode_gemini_err"
        bad_pilot = Pilot(
            self.root,
            bad_run,
            PilotOptions(problems=1, approaches=1),
            llm=self.llm,
            judge=self.judge,
        )
        with patch.dict(
            "os.environ",
            self._clean_env(
                LLM_API_STYLE="gemini",
                LLM_MODEL="gemma-4-31b-it",
                LLM_JSON_MODE="schema",
            ),
            clear=True,
        ):
            with self.assertRaisesRegex(SettingsError, "LLM_JSON_MODE"):
                bad_pilot.run(["P1", "P2"])
        self.assertFalse((bad_run / "manifest.json").exists())

        class _FakeHTTPResponse(io.BytesIO):
            status = 200
            headers: dict[str, str] = {}

        def openai_http_reply(content: str) -> _FakeHTTPResponse:
            body = {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            }
            return _FakeHTTPResponse(json.dumps(body).encode("utf-8"))

        # 2. Default off keeps payload without response_format and preserves baseline prompt_version.
        sent_off: list[dict[str, object]] = []

        def fake_open_off(request, timeout=None):
            sent_off.append(json.loads(request.data.decode("utf-8")))
            return openai_http_reply(json.dumps([APPROACHES[0]]))

        run_off = self.root / "run_json_mode_off"
        with (
            patch.dict("os.environ", base_openai_env, clear=True),
            patch("codegen.pilot.accepted_counts", return_value={"s/1": 2}),
            patch("codegen.pilot.iter_problems", return_value=iter([problem("s/1")])),
            patch(
                "codegen.llm.client.urllib.request.urlopen",
                side_effect=fake_open_off,
            ),
        ):
            client_off = LLMClient.from_env(raw_output_dir=run_off / "raw")
            pilot_off = Pilot(
                self.root,
                run_off,
                PilotOptions(problems=1, approaches=1),
                llm=client_off,
                judge=self.judge,
            )
            pilot_off.run(["P1", "P2"])
        self.assertEqual(len(sent_off), 1)
        self.assertNotIn("response_format", sent_off[0])
        manifest_off = json.loads(
            (run_off / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest_off["json_mode"], "off")
        self.assertEqual(manifest_off["generation"]["json_mode"], "off")
        self.assertNotIn("json_schema_stripped_keywords", manifest_off)
        self.assertNotIn("wire_schema_sha256", manifest_off)

        # 3. LLM_JSON_MODE=schema strips uniqueItems on wire only, keeps original schema for validation & manifest provenance.
        from config.settings import strip_schema_keywords, wire_schema_sha256

        sent_schema: list[dict[str, object]] = []

        def fake_open_schema(request, timeout=None):
            sent_schema.append(json.loads(request.data.decode("utf-8")))
            return openai_http_reply(json.dumps([APPROACHES[0]]))

        run_schema = self.root / "run_json_mode_schema"
        schema_env = {**base_openai_env, "LLM_JSON_MODE": "schema"}
        with (
            patch.dict("os.environ", schema_env, clear=True),
            patch("codegen.pilot.accepted_counts", return_value={"s/1": 2}),
            patch("codegen.pilot.iter_problems", return_value=iter([problem("s/1")])),
            patch(
                "codegen.llm.client.urllib.request.urlopen",
                side_effect=fake_open_schema,
            ),
        ):
            client_schema = LLMClient.from_env(raw_output_dir=run_schema / "raw")
            pilot_schema = Pilot(
                self.root,
                run_schema,
                PilotOptions(problems=1, approaches=1),
                llm=client_schema,
                judge=self.judge,
            )
            pilot_schema.run(["P1", "P2"])
        self.assertEqual(len(sent_schema), 1)
        expected_p2_schema = {
            **pilot_schema.schemas["approach"],
            "minItems": 1,
            "maxItems": 1,
        }
        expected_wire_schema = strip_schema_keywords(
            expected_p2_schema, ("uniqueItems",)
        )
        expected_wire_sha = wire_schema_sha256(expected_wire_schema)
        self.assertNotIn('"uniqueItems"', json.dumps(expected_wire_schema))
        self.assertIn('"uniqueItems"', json.dumps(pilot_schema.schemas["approach"]))
        self.assertEqual(
            sent_schema[0]["response_format"],
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "approach",
                    "strict": True,
                    "schema": expected_wire_schema,
                },
            },
        )
        manifest_schema = json.loads(
            (run_schema / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest_schema["json_mode"], "schema")
        self.assertEqual(manifest_schema["generation"]["json_mode"], "schema")
        self.assertEqual(
            manifest_schema["json_schema_stripped_keywords"], ["uniqueItems"]
        )
        self.assertEqual(manifest_schema["wire_schema_sha256"], expected_wire_sha)
        self.assertEqual(
            manifest_schema["generation"]["json_schema_stripped_keywords"],
            ["uniqueItems"],
        )
        self.assertEqual(
            manifest_schema["generation"]["wire_schema_sha256"], expected_wire_sha
        )
        self.assertEqual(
            manifest_schema["prompt_version"], manifest_off["prompt_version"]
        )
        p2_rows = pilot_schema.load("P2")
        self.assertEqual(len(p2_rows), 1)
        self.assertTrue(p2_rows[0]["json_valid"])

        # 3b. Duplicate requiredConcepts still fails local validation against full original schema (no retry).
        dup_approach = {
            **APPROACHES[0],
            "requiredConcepts": ["greedy", "greedy"],
        }
        dup_calls = 0

        def fake_open_dup(request, timeout=None):
            nonlocal dup_calls
            dup_calls += 1
            return openai_http_reply(json.dumps([dup_approach]))

        run_dup = self.root / "run_json_mode_dup"
        with (
            patch.dict("os.environ", schema_env, clear=True),
            patch("codegen.pilot.accepted_counts", return_value={"s/1": 2}),
            patch("codegen.pilot.iter_problems", return_value=iter([problem("s/1")])),
            patch(
                "codegen.llm.client.urllib.request.urlopen",
                side_effect=fake_open_dup,
            ),
        ):
            client_dup = LLMClient.from_env(raw_output_dir=run_dup / "raw")
            pilot_dup = Pilot(
                self.root,
                run_dup,
                PilotOptions(problems=1, approaches=1),
                llm=client_dup,
                judge=self.judge,
            )
            pilot_dup.run(["P1", "P2"])
        self.assertEqual(dup_calls, 1)
        dup_rows = pilot_dup.load("P2")
        self.assertEqual(len(dup_rows), 1)
        self.assertFalse(dup_rows[0]["json_valid"])
        self.assertIn("non-unique", dup_rows[0]["parse_error"])

        # 4. Resume with different json_mode or LLM_JSON_SCHEMA_STRIP fails without modifying manifest.
        off_before = (run_off / "manifest.json").read_bytes()
        with patch.dict("os.environ", schema_env, clear=True):
            with self.assertRaises(ProvenanceError):
                Pilot(
                    self.root,
                    run_off,
                    PilotOptions(problems=1, approaches=1),
                    llm=self.llm,
                    judge=self.judge,
                ).run(["P2"])
        self.assertEqual((run_off / "manifest.json").read_bytes(), off_before)

        schema_before = (run_schema / "manifest.json").read_bytes()
        for mismatched_env in (
            base_openai_env,
            {**schema_env, "LLM_JSON_SCHEMA_STRIP": ""},
            {**schema_env, "LLM_JSON_SCHEMA_STRIP": "uniqueItems,minLength"},
        ):
            with self.subTest(
                mismatched_env=mismatched_env.get("LLM_JSON_SCHEMA_STRIP")
            ):
                with patch.dict("os.environ", mismatched_env, clear=True):
                    with self.assertRaises(ProvenanceError):
                        Pilot(
                            self.root,
                            run_schema,
                            PilotOptions(problems=1, approaches=1),
                            llm=self.llm,
                            judge=self.judge,
                        ).run(["P2"])
                self.assertEqual(
                    (run_schema / "manifest.json").read_bytes(), schema_before
                )


if __name__ == "__main__":
    unittest.main()
