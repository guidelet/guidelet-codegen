"""Unit tests for scripts/analyze_m1_ablation.py (B9 + R1 copying diagnostic)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.analyze_m1_ablation import (
    analyze_r1_copying_diagnostic,
    collect_generation_errors,
    compare_pair,
    mcnemar_exact_p,
    normalize_cpp_code,
    run_analysis,
)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


class AnalyzeM1AblationTests(unittest.TestCase):
    def test_mcnemar_exact_p_and_compare_pair_deterministic(self) -> None:
        self.assertEqual(mcnemar_exact_p(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact_p(4, 0), 0.125)
        self.assertAlmostEqual(mcnemar_exact_p(5, 0), 0.0625)
        self.assertAlmostEqual(mcnemar_exact_p(3, 3), 1.0)

        ids = ["1/A", "2/A", "3/A", "4/A", "5/A"]
        vec_a = [1, 0, 0, 1, 0]
        vec_b = [1, 1, 1, 0, 0]
        c1 = compare_pair("4a", "4b", vec_a, vec_b, ids, resamples=2000, seed=42)
        c2 = compare_pair("4a", "4b", vec_a, vec_b, ids, resamples=2000, seed=42)
        self.assertEqual(c1, c2)
        self.assertEqual(c1.b_improved, 2)
        self.assertEqual(c1.c_regressed, 1)
        self.assertEqual(c1.improved_ids, ["2/A", "3/A"])
        self.assertEqual(c1.regressed_ids, ["4/A"])
        self.assertAlmostEqual(c1.delta, 0.2)
        self.assertLessEqual(c1.ci95_low, c1.delta)
        self.assertLessEqual(c1.delta, c1.ci95_high)

    def test_normalize_cpp_code_strips_comments_and_whitespace_but_keeps_strings(
        self,
    ) -> None:
        raw = """
        // header comment
        #include <iostream>
        /* multi-line
           block comment */
        int main() {
            const char* s = "http://example.com /* keep */";
            return 0; // trailing
        }
        """
        norm = normalize_cpp_code(raw)
        self.assertNotIn("header", norm)
        self.assertNotIn("multi-line", norm)
        self.assertNotIn("trailing", norm)
        self.assertIn('"http://example.com/*keep*/"', norm)
        self.assertFalse(any(ch.isspace() for ch in norm))

    def test_end_to_end_read_only_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            problems = [{"id": "1/A"}, {"id": "2/A"}, {"id": "3/A"}]
            refs_path = root / "references.jsonl"
            _write_jsonl(
                refs_path,
                [
                    {
                        "problem_id": "1/A",
                        "source_submission_id": "r1",
                        "language": "CPP",
                        "code": "// ref comment\nint main(){int x; return x;}\n",
                    },
                    {
                        "problem_id": "1/A",
                        "source_submission_id": "r2",
                        "language": "CPP",
                        "code": "int main(){return 999;}",
                    },
                    {
                        "problem_id": "2/A",
                        "source_submission_id": "r3",
                        "language": "CPP",
                        "code": "int main(){int a=1,b=2,c=3,d=4;return a+b+c+d;}",
                    },
                ],
            )

            # 4a: 1/A AC, 2/A WA, 3/A P2 fail (0)
            d4a = root / "4a"
            _write_jsonl(d4a / "pilot_problems.jsonl", problems)
            _write_jsonl(
                d4a / "judge_results.jsonl",
                [
                    {
                        "problem_id": "1/A",
                        "approach_id": "A1",
                        "verdict": "AC",
                        "error": None,
                    },
                    {
                        "problem_id": "2/A",
                        "approach_id": "A1",
                        "verdict": "WA",
                        "error": None,
                    },
                ],
            )

            # 4b: PH fixes 2/A -> AC
            d4b = root / "4b"
            _write_jsonl(d4b / "pilot_problems.jsonl", problems)
            _write_jsonl(
                d4b / "harness.jsonl",
                [
                    {
                        "problem_id": "1/A",
                        "approach_id": "A1",
                        "approach_index": 0,
                        "round": 0,
                        "verdict": "AC",
                        "counts": {
                            "AC": 1,
                            "WA": 0,
                            "CE": 0,
                            "RE": 0,
                            "TLE": 0,
                            "MLE": 0,
                            "OLE": 0,
                        },
                        "failing_test_id": None,
                        "code_valid": True,
                        "source": "int main(){}",
                        "source_sha256": "a",
                        "prompt_sha256": "p",
                        "model_id": "m",
                        "revision": "rev",
                        "serving_mode": "self-hosted-vllm",
                        "prompt_version": "pv",
                        "feedback_mode": "verdict_only",
                        "judged_at": "2026-11-20T00:00:00+00:00",
                        "error": None,
                    },
                    {
                        "problem_id": "2/A",
                        "approach_id": "A1",
                        "approach_index": 0,
                        "round": 0,
                        "verdict": "WA",
                        "counts": {
                            "AC": 0,
                            "WA": 1,
                            "CE": 0,
                            "RE": 0,
                            "TLE": 0,
                            "MLE": 0,
                            "OLE": 0,
                        },
                        "failing_test_id": "1",
                        "code_valid": True,
                        "source": "int main(){return 1;}",
                        "source_sha256": "b",
                        "prompt_sha256": "p",
                        "model_id": "m",
                        "revision": "rev",
                        "serving_mode": "self-hosted-vllm",
                        "prompt_version": "pv",
                        "feedback_mode": "verdict_only",
                        "judged_at": "2026-11-20T00:00:00+00:00",
                        "error": None,
                    },
                    {
                        "problem_id": "2/A",
                        "approach_id": "A1",
                        "approach_index": 0,
                        "round": 1,
                        "verdict": "AC",
                        "counts": {
                            "AC": 1,
                            "WA": 0,
                            "CE": 0,
                            "RE": 0,
                            "TLE": 0,
                            "MLE": 0,
                            "OLE": 0,
                        },
                        "failing_test_id": None,
                        "code_valid": True,
                        "source": "int main(){return 0;}",
                        "source_sha256": "c",
                        "prompt_sha256": "p",
                        "model_id": "m",
                        "revision": "rev",
                        "serving_mode": "self-hosted-vllm",
                        "prompt_version": "pv",
                        "feedback_mode": "verdict_only",
                        "judged_at": "2026-11-20T00:00:00+00:00",
                        "error": None,
                    },
                ],
            )

            # 4d-1: 1/A identical to r1 after normalization, 2/A different, 3/A P2 JSON error
            d4d1 = root / "4d1"
            _write_jsonl(d4d1 / "pilot_problems.jsonl", problems)
            _write_jsonl(
                d4d1 / "approaches.jsonl",
                [
                    {
                        "problem_id": "1/A",
                        "approach_id": "A1",
                        "json_valid": True,
                        "parse_error": None,
                    },
                    {
                        "problem_id": "2/A",
                        "approach_id": "A1",
                        "json_valid": True,
                        "parse_error": None,
                    },
                    {
                        "problem_id": "3/A",
                        "approach_id": "A1",
                        "json_valid": False,
                        "parse_error": "JSONDecodeError: bad",
                    },
                ],
            )
            _write_jsonl(
                d4d1 / "codes.jsonl",
                [
                    {
                        "problem_id": "1/A",
                        "approach_id": "A1",
                        "code_valid": True,
                        "code_error": None,
                        "source": "/* gen */\nint main() {\n  int x;\n  return x;\n}\n",
                        "reference_ids": ["r1", "r2"],
                    },
                    {
                        "problem_id": "2/A",
                        "approach_id": "A1",
                        "code_valid": True,
                        "code_error": None,
                        "source": "void solve(){}",
                        "reference_ids": ["r3"],
                    },
                ],
            )
            _write_jsonl(
                d4d1 / "judge_results.jsonl",
                [
                    {
                        "problem_id": "1/A",
                        "approach_id": "A1",
                        "verdict": "AC",
                        "error": None,
                    },
                    {
                        "problem_id": "2/A",
                        "approach_id": "A1",
                        "verdict": "AC",
                        "error": None,
                    },
                ],
            )

            diag = analyze_r1_copying_diagnostic(d4d1, refs_path)
            self.assertEqual(diag["code_valid_count"], 2)
            self.assertEqual(diag["count_ge_0_9"], 1)
            self.assertEqual(diag["count_ge_0_7"], 1)
            self.assertAlmostEqual(diag["distribution"]["max"], 1.0)

            errs = collect_generation_errors(d4d1)
            self.assertEqual(len(errs), 1)
            self.assertEqual(errs[0]["problem_id"], "3/A")
            self.assertEqual(errs[0]["stage"], "P2")

            report = run_analysis(
                {"4a": d4a, "4b": d4b, "4c": d4b, "4d-1": d4d1, "4d-2": d4b},
                refs_path,
                pairs=(("4a", "4b"), ("4a", "4d-1")),
                resamples=500,
                seed=42,
            )
            self.assertEqual(report["cell_ac_counts"]["4a"], 1)
            self.assertEqual(report["cell_ac_counts"]["4b"], 2)
            self.assertEqual(report["b9_comparisons"][0]["improved_ids"], ["2/A"])


if __name__ == "__main__":
    unittest.main()
