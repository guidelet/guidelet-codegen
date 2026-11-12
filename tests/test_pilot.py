import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from codegen.fidelity.metrics import (
    compute_metrics,
    distinct_approaches,
    jaccard,
    normalize_complexity,
)
from codegen.fidelity.case_studies import case_study_section
from codegen.judge.http_client import CaseResult, JudgeTest, summarize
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


if __name__ == "__main__":
    unittest.main()
