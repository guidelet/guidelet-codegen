import io
import json
import os
import tempfile
import unittest
from dataclasses import replace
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
from codegen.pilot import Pilot, PilotOptions, extract_python_code, main, read_jsonl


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
            "GOOGLE_API_KEY",
            "LLM_URL",
            "LLM_API_STYLE",
            "LLM_MODEL",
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
                    JUDGE_URL="http://judge.test", JUDGE_API_KEY="fake-key"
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


if __name__ == "__main__":
    unittest.main()
