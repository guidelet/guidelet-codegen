"""Offline unit and integration tests for H1 repair harness (T1, T3: no network)."""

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

from codegen.harness import (
    FailingTestFeedbackStrategy,
    HarnessConfig,
    HarnessConfigError,
    VerdictOnlyFeedbackStrategy,
    resolve_feedback_strategy,
)
from codegen.judge.http_client import (
    CaseResult,
    JudgeConfigError,
    JudgeError,
    JudgeTest,
    summarize,
)
from codegen.llm.budget import BudgetStop
from codegen.pilot import Pilot, PilotOptions, main, read_jsonl
from config.settings import REPO_ROOT
from tests.test_baseline import SAMPLE_APPROACHES, _write_snapshot
from tests.test_grounding_port import (
    BASELINE_PROMPT_VERSIONS_DD37AC1,
    EXPECTED_EXPORT_KEYS,
    FakeReferenceProvider,
)

REQUIRED_HARNESS_KEYS: frozenset[str] = frozenset(
    {
        "problem_id",
        "approach_id",
        "approach_index",
        "round",
        "verdict",
        "counts",
        "failing_test_id",
        "source_sha256",
        "prompt_sha256",
        "model_id",
        "revision",
        "serving_mode",
        "prompt_version",
        "feedback_mode",
        "judged_at",
        "error",
    }
)


def _cpp_fence(tag: str) -> str:
    return f"```cpp\n// {tag}\n#include <iostream>\nint main() {{ return 0; }}\n```"


def _cpp_code(tag: str) -> str:
    return f"// {tag}\n#include <iostream>\nint main() {{ return 0; }}\n"


class HarnessH1Tests(unittest.TestCase):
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
            "HARNESS_MAX_REPAIR_ROUNDS",
            "HARNESS_MAX_FEEDBACK_CHARS",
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
        _write_snapshot(
            self.snapshot_dir,
            problems=[
                {
                    "id": "200/B",
                    "contest_id": "200",
                    "contest_start": 1340000000,
                    "rating": 1000,
                    "statement": "Problem B\nAverage\n",
                    "time_limit": 2.0,
                    "memory_limit": 512,
                    "tests": [
                        {"input": "1\n10\n", "output": "10\n"},
                        {
                            "input": "SECRET_INPUT_TOKEN_2\n",
                            "output": "SECRET_EXPECTED_TOKEN_2\n",
                        },
                    ],
                }
            ],
            selection_ids=["200/B"],
        )
        self.clock = lambda: datetime(2026, 11, 19, 9, 30, tzinfo=UTC)
        self.repair_template = (
            REPO_ROOT / "codegen/prompts/p3_repair_cpp17.txt"
        ).read_text(encoding="utf-8")
        self.expected_repair_pv = (
            "p3_repair_cpp17@"
            + hashlib.sha256(self.repair_template.encode("utf-8")).hexdigest()[:12]
        )

    def _make_pilot(
        self,
        run_dir: Path,
        *,
        llm: Mock,
        judge: Mock,
        feedback: str | None = "verdict_only",
        rounds: int = 2,
        max_chars: int = 2000,
        approaches: int = 1,
        harness: bool = True,
        reference_provider: FakeReferenceProvider | None = None,
        references_n: int = 0,
        prompts_dir: Path | None = None,
    ) -> Pilot:
        return Pilot(
            self.snapshot_dir,
            run_dir,
            PilotOptions(
                approaches=approaches,
                problem_source="eval-snapshot",
                eval_snapshot_dir=str(self.snapshot_dir),
                language="cpp17",
                harness=harness,
                harness_rounds=rounds,
                harness_feedback=feedback,
                harness_max_feedback_chars=max_chars,
                references_n=references_n,
            ),
            llm=llm,
            judge=judge,
            clock=self.clock,
            prompts_dir=prompts_dir,
            reference_provider=reference_provider,
        )

    def test_ac_at_round_0_makes_no_repair_llm_calls(self) -> None:
        llm = Mock()
        llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            _cpp_fence("round0_ac"),
        ]
        judge = Mock()
        judge.evaluate.return_value = summarize(
            [
                CaseResult("1", "AC", "10\n", "", 5),
                CaseResult("2", "AC", "SECRET_EXPECTED_TOKEN_2\n", "", 6),
            ]
        )
        run_dir = self.root / "run_ac_r0"
        pilot = self._make_pilot(run_dir, llm=llm, judge=judge)
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it"),
            clear=True,
        ):
            pilot.run(["P1", "P2", "P3", "PH"])

        self.assertEqual(llm.chat.call_count, 2)  # 1 P2 + 1 P3, 0 repair calls.
        self.assertEqual(judge.evaluate.call_count, 1)
        rows = read_jsonl(run_dir / "harness.jsonl")
        self.assertEqual(len(rows), 1)
        self.assertTrue(REQUIRED_HARNESS_KEYS.issubset(rows[0].keys()))
        self.assertEqual(rows[0]["round"], 0)
        self.assertEqual(rows[0]["verdict"], "AC")
        self.assertIsNone(rows[0]["failing_test_id"])
        self.assertEqual(
            rows[0]["prompt_version"],
            BASELINE_PROMPT_VERSIONS_DD37AC1["p3_code_cpp17"],
        )
        self.assertEqual(rows[0]["feedback_mode"], "verdict_only")
        self.assertEqual(rows[0]["judged_at"], "2026-11-19T09:30:00+00:00")
        self.assertIsNone(rows[0]["error"])

        exported = read_jsonl(run_dir / "codes_export.jsonl")
        self.assertEqual(len(exported), 1)
        self.assertEqual(set(exported[0].keys()), EXPECTED_EXPORT_KEYS)
        self.assertEqual(exported[0]["source"], _cpp_code("round0_ac"))
        self.assertEqual(
            exported[0]["prompt_version"],
            BASELINE_PROMPT_VERSIONS_DD37AC1["p3_code_cpp17"],
        )

    def test_wa_then_ac_at_round_1_stops_early_and_exports_round_1_code(self) -> None:
        llm = Mock()
        llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            _cpp_fence("round0_wa"),
            _cpp_fence("round1_ac"),
        ]
        judge = Mock()
        judge.evaluate.side_effect = [
            summarize(
                [
                    CaseResult("1", "AC", "10\n", "", 4),
                    CaseResult("2", "WA", "SECRET_STDOUT_TOKEN_2\n", "", 5),
                ]
            ),
            summarize(
                [
                    CaseResult("1", "AC", "10\n", "", 4),
                    CaseResult("2", "AC", "SECRET_EXPECTED_TOKEN_2\n", "", 5),
                ]
            ),
        ]
        run_dir = self.root / "run_wa_ac_r1"
        pilot = self._make_pilot(run_dir, llm=llm, judge=judge, rounds=2)
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it"),
            clear=True,
        ):
            pilot.run(["P1", "P2", "P3", "PH"])

        self.assertEqual(llm.chat.call_count, 3)  # P2 + P3 + 1 repair (round 1).
        self.assertEqual(judge.evaluate.call_count, 2)
        rows = read_jsonl(run_dir / "harness.jsonl")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["round"], 0)
        self.assertEqual(rows[0]["verdict"], "WA")
        self.assertEqual(rows[0]["failing_test_id"], "2")
        self.assertEqual(rows[1]["round"], 1)
        self.assertEqual(rows[1]["verdict"], "AC")
        self.assertIsNone(rows[1]["failing_test_id"])
        self.assertEqual(rows[1]["prompt_version"], self.expected_repair_pv)

        exported = read_jsonl(run_dir / "codes_export.jsonl")
        self.assertEqual(len(exported), 1)
        self.assertEqual(set(exported[0].keys()), EXPECTED_EXPORT_KEYS)
        self.assertEqual(exported[0]["source"], _cpp_code("round1_ac"))
        self.assertEqual(exported[0]["prompt_version"], self.expected_repair_pv)

        export_manifest = json.loads(
            (run_dir / "codes_export.manifest.json").read_text(encoding="utf-8")
        )
        self.assertTrue(export_manifest["harness_enabled"])
        self.assertEqual(export_manifest["feedback_mode"], "verdict_only")
        self.assertEqual(export_manifest["max_repair_rounds"], 2)
        self.assertEqual(export_manifest["rounds"], 2)
        self.assertEqual(export_manifest["pairs"][0]["selected_round"], 1)
        self.assertEqual(export_manifest["pairs"][0]["verdict"], "AC")

    def test_non_ac_exhausts_all_k_rounds_and_keeps_last_valid_code(self) -> None:
        llm = Mock()
        llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            _cpp_fence("round0_wa"),
            _cpp_fence("round1_tle"),
            _cpp_fence("round2_re"),
        ]
        judge = Mock()
        judge.evaluate.side_effect = [
            summarize([CaseResult("1", "WA", "0\n", "", 4)]),
            summarize([CaseResult("1", "TLE", "", "", 2000)]),
            summarize([CaseResult("1", "RE", "", "segfault", 10)]),
        ]
        run_dir = self.root / "run_wa_all_k"
        pilot = self._make_pilot(run_dir, llm=llm, judge=judge, rounds=2)
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it"),
            clear=True,
        ):
            pilot.run(["P1", "P2", "P3", "PH"])

        rows = read_jsonl(run_dir / "harness.jsonl")
        self.assertEqual([r["round"] for r in rows], [0, 1, 2])
        self.assertEqual([r["verdict"] for r in rows], ["WA", "TLE", "RE"])
        exported = read_jsonl(run_dir / "codes_export.jsonl")
        self.assertEqual(exported[0]["source"], _cpp_code("round2_re"))
        self.assertEqual(exported[0]["prompt_version"], self.expected_repair_pv)

    def test_llm_repair_code_extraction_failure_stops_pair_and_keeps_last_valid(
        self,
    ) -> None:
        llm = Mock()
        llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            _cpp_fence("round0_wa"),
            _cpp_fence("round1_wa"),
            "I could not produce a valid C++ fenced block in round 2.",
        ]
        judge = Mock()
        judge.evaluate.side_effect = [
            summarize([CaseResult("1", "WA", "0\n", "", 4)]),
            summarize([CaseResult("1", "WA", "1\n", "", 4)]),
        ]
        run_dir = self.root / "run_extract_fail"
        pilot = self._make_pilot(run_dir, llm=llm, judge=judge, rounds=3)
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it"),
            clear=True,
        ):
            pilot.run(["P1", "P2", "P3", "PH"])

        # Round 3 is not attempted after Round 2 failed extraction.
        self.assertEqual(judge.evaluate.call_count, 2)
        rows = read_jsonl(run_dir / "harness.jsonl")
        self.assertEqual(len(rows), 3)
        self.assertFalse(rows[2]["code_valid"])
        self.assertIsNone(rows[2]["verdict"])
        self.assertIn("CodeExtractionError", rows[2]["error"])

        # Export retains Round 1's valid code (not Round 0 and not None).
        exported = read_jsonl(run_dir / "codes_export.jsonl")
        self.assertEqual(len(exported), 1)
        self.assertEqual(exported[0]["source"], _cpp_code("round1_wa"))
        self.assertEqual(exported[0]["prompt_version"], self.expected_repair_pv)

    def test_judge_infrastructure_error_stops_job_checkpoints_and_resumes(self) -> None:
        llm = Mock()
        llm.chat.side_effect = [
            json.dumps(SAMPLE_APPROACHES[:2]),
            _cpp_fence("a1_r0"),
            _cpp_fence("a2_r0"),
            _cpp_fence("a1_r1_fixed"),
        ]
        judge = Mock()
        judge.evaluate.side_effect = [
            summarize([CaseResult("1", "WA", "0\n", "", 5)]),
            JudgeError("Judge HTTP 503"),
        ]
        run_dir = self.root / "run_judge_err"
        pilot = self._make_pilot(run_dir, llm=llm, judge=judge, approaches=2, rounds=1)
        env = self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it")
        with patch.dict("os.environ", env, clear=True):
            with self.assertRaises(JudgeError):
                pilot.run(["P1", "P2", "P3", "PH"])

        # Checkpoint exists; round 1 error is NOT mapped to WA; A2 was never judged!
        rows = read_jsonl(run_dir / "harness.jsonl")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["approach_id"], "A1")
        self.assertEqual(rows[0]["round"], 0)
        self.assertEqual(rows[0]["verdict"], "WA")
        self.assertEqual(rows[1]["approach_id"], "A1")
        self.assertEqual(rows[1]["round"], 1)
        self.assertIsNone(rows[1]["verdict"])
        self.assertIn("JudgeError", rows[1]["error"])

        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["executions"][-1]["step_status"]["PH"], "incomplete")

        # Resume after judge recovers: A1 round 0 is skipped; A1 round 1 and A2 round 0 run.
        llm.reset_mock()
        llm.chat.side_effect = [_cpp_fence("a1_r1_retry_ac")]
        judge.reset_mock()
        judge.evaluate.side_effect = [
            summarize([CaseResult("1", "AC", "10\n", "", 4)]),  # A1 round 1
            summarize([CaseResult("1", "AC", "10\n", "", 4)]),  # A2 round 0
        ]
        resumed = self._make_pilot(
            run_dir, llm=llm, judge=judge, approaches=2, rounds=1
        )
        with patch.dict("os.environ", env, clear=True):
            resumed.run(["PH"])

        self.assertEqual(llm.chat.call_count, 1)
        self.assertEqual(judge.evaluate.call_count, 2)
        rows_after = read_jsonl(run_dir / "harness.jsonl")
        self.assertEqual(len(rows_after), 3)
        self.assertEqual(
            [(r["approach_id"], r["round"], r["verdict"]) for r in rows_after],
            [("A1", 0, "WA"), ("A1", 1, "AC"), ("A2", 0, "AC")],
        )

    def test_budget_stop_mid_round_checkpoints_exits_3_and_resumes_exact_round(
        self,
    ) -> None:
        llm = Mock()
        llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            _cpp_fence("r0_wa"),
            _cpp_fence("r1_wa"),
            BudgetStop("local rolling 60s budget"),
        ]
        judge = Mock()
        judge.evaluate.side_effect = [
            summarize([CaseResult("1", "WA", "0\n", "", 4)]),
            summarize([CaseResult("1", "WA", "1\n", "", 4)]),
        ]
        run_dir = self.root / "run_budget_stop"
        pilot = self._make_pilot(
            run_dir, llm=llm, judge=judge, feedback="failing_test", rounds=2
        )
        env = self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it")
        with patch.dict("os.environ", env, clear=True):
            with self.assertRaises(BudgetStop):
                pilot.run(["P1", "P2", "P3", "PH"])

        rows = read_jsonl(run_dir / "harness.jsonl")
        self.assertEqual([r["round"] for r in rows], [0, 1])
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertIn("quota_stop", manifest)

        # CLI returns 3 on BudgetStop.
        with (
            patch("codegen.pilot.load_dotenv"),
            patch.dict("os.environ", env, clear=True),
            patch("codegen.pilot.Pilot.run", side_effect=BudgetStop("quota")),
        ):
            self.assertEqual(
                main(
                    [
                        "--problem-source",
                        "eval-snapshot",
                        "--eval-snapshot-dir",
                        str(self.snapshot_dir),
                        "--language",
                        "cpp17",
                        "--harness",
                        "--harness-feedback",
                        "failing_test",
                        "--run-dir",
                        str(run_dir),
                    ]
                ),
                3,
            )

        # Resume on same run-dir: rounds 0 and 1 are skipped; only round 2 runs!
        llm.reset_mock()
        llm.chat.side_effect = [_cpp_fence("r2_ac")]
        judge.reset_mock()
        judge.evaluate.side_effect = [summarize([CaseResult("1", "AC", "10\n", "", 4)])]
        resumed = self._make_pilot(
            run_dir, llm=llm, judge=judge, feedback="failing_test", rounds=2
        )
        with patch.dict("os.environ", env, clear=True):
            resumed.run(["PH"])

        self.assertEqual(llm.chat.call_count, 1)
        self.assertEqual(judge.evaluate.call_count, 1)
        rows_after = read_jsonl(run_dir / "harness.jsonl")
        self.assertEqual([r["round"] for r in rows_after], [0, 1, 2])
        self.assertEqual(rows_after[2]["verdict"], "AC")
        exported = read_jsonl(run_dir / "codes_export.jsonl")
        self.assertEqual(exported[0]["source"], _cpp_code("r2_ac"))

    def test_k_equals_0_matches_baseline_export(self) -> None:
        llm = Mock()
        llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            _cpp_fence("baseline_k0"),
        ]
        judge = Mock()
        judge.evaluate.return_value = summarize([CaseResult("1", "WA", "0\n", "", 4)])
        run_dir = self.root / "run_k0"
        pilot = self._make_pilot(run_dir, llm=llm, judge=judge, rounds=0)
        with patch.dict(
            "os.environ",
            self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it"),
            clear=True,
        ):
            pilot.run(["P1", "P2", "P3"])
            baseline_export = read_jsonl(run_dir / "codes_export.jsonl")
            pilot.run(["PH"])

        self.assertEqual(llm.chat.call_count, 2)  # No repair LLM calls when K=0.
        self.assertEqual(judge.evaluate.call_count, 1)
        rows = read_jsonl(run_dir / "harness.jsonl")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["round"], 0)
        self.assertEqual(read_jsonl(run_dir / "codes_export.jsonl"), baseline_export)

    def test_feedback_modes_truncation_missing_config_and_resume_conflict(self) -> None:
        tests = [
            JudgeTest("1", "1\n10\n", "10\n"),
            JudgeTest(
                "2",
                "SECRET_INPUT_TOKEN_2 " + "I" * 400,
                "SECRET_EXPECTED_TOKEN_2 " + "E" * 400,
            ),
        ]
        judge_res = summarize(
            [
                CaseResult("1", "AC", "10\n", "", 3),
                CaseResult("2", "WA", "SECRET_STDOUT_TOKEN_2 " + "O" * 400, "", 5),
            ]
        )

        # 1. verdict_only omits all test inputs, expected outputs, and stdouts.
        vo_strategy = VerdictOnlyFeedbackStrategy()
        vo_text = vo_strategy.format_feedback(judge_res, tests, max_chars=2000)
        self.assertIn("Verdict: WA", vo_text)
        self.assertIn("AC=1, WA=1, CE=0, RE=0, TLE=0, MLE=0, OLE=0", vo_text)
        self.assertNotIn("SECRET_INPUT_TOKEN_2", vo_text)
        self.assertNotIn("SECRET_EXPECTED_TOKEN_2", vo_text)
        self.assertNotIn("SECRET_STDOUT_TOKEN_2", vo_text)

        # Verify in full Pilot repair prompt for verdict_only.
        llm = Mock()
        llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            _cpp_fence("r0"),
            _cpp_fence("r1"),
        ]
        judge = Mock()
        judge.evaluate.side_effect = [
            judge_res,
            summarize([CaseResult("1", "AC", "10\n", "", 3)]),
        ]
        pilot_vo = self._make_pilot(
            self.root / "run_vo",
            llm=llm,
            judge=judge,
            feedback="verdict_only",
            rounds=1,
        )
        env = self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it")
        with patch.dict("os.environ", env, clear=True):
            pilot_vo.run(["P1", "P2", "P3", "PH"])
        repair_prompt_vo = llm.chat.call_args_list[2].args[0]
        self.assertNotIn("SECRET_INPUT_TOKEN_2", repair_prompt_vo)
        self.assertNotIn("SECRET_EXPECTED_TOKEN_2", repair_prompt_vo)
        self.assertNotIn("SECRET_STDOUT_TOKEN_2", repair_prompt_vo)

        # 2. failing_test includes first failing test details and truncates to exact max_feedback_chars.
        ft_strategy = FailingTestFeedbackStrategy()
        ft_full = ft_strategy.format_feedback(judge_res, tests, max_chars=5000)
        self.assertIn("SECRET_INPUT_TOKEN_2", ft_full)
        self.assertIn("SECRET_EXPECTED_TOKEN_2", ft_full)
        self.assertIn("SECRET_STDOUT_TOKEN_2", ft_full)

        for limit in (220, 300, 450):
            ft_clipped = ft_strategy.format_feedback(judge_res, tests, max_chars=limit)
            self.assertEqual(len(ft_clipped), limit)

        # 3. Missing harness.feedback raises HarnessConfigError at startup (C1).
        with self.assertRaises(HarnessConfigError):
            HarnessConfig()
        with self.assertRaises(HarnessConfigError):
            HarnessConfig(feedback="   ")
        with self.assertRaises(HarnessConfigError):
            resolve_feedback_strategy(None)
        with self.assertRaises(HarnessConfigError):
            self._make_pilot(
                self.root / "run_missing_fb", llm=llm, judge=judge, feedback=None
            )

        with (
            patch("codegen.pilot.load_dotenv"),
            patch.dict("os.environ", env, clear=True),
            self.assertLogs("codegen.pilot", level="ERROR"),
        ):
            self.assertEqual(
                main(
                    [
                        "--problem-source",
                        "eval-snapshot",
                        "--eval-snapshot-dir",
                        str(self.snapshot_dir),
                        "--language",
                        "cpp17",
                        "--harness",
                        "--run-dir",
                        str(self.root / "cli_no_fb"),
                    ]
                ),
                2,
            )

        # 4. Resuming same run-dir with different feedback mode fails without overwriting.
        manifest_before = (self.root / "run_vo" / "manifest.json").read_bytes()
        harness_before = (self.root / "run_vo" / "harness.jsonl").read_bytes()
        pilot_conflict = self._make_pilot(
            self.root / "run_vo",
            llm=llm,
            judge=judge,
            feedback="failing_test",
            rounds=1,
        )
        with patch.dict("os.environ", env, clear=True):
            with self.assertRaises(HarnessConfigError):
                pilot_conflict.run(["PH"])
        self.assertEqual(
            (self.root / "run_vo" / "manifest.json").read_bytes(), manifest_before
        )
        self.assertEqual(
            (self.root / "run_vo" / "harness.jsonl").read_bytes(), harness_before
        )

    def test_matrix_r1_off_on_by_h1_off_on(self) -> None:
        custom_prompts = self.root / "prompts_matrix"
        shutil.copytree(REPO_ROOT / "codegen/prompts", custom_prompts)
        (custom_prompts / "p2_approaches_grounded.txt").write_text(
            (custom_prompts / "p2_approaches.txt").read_text(encoding="utf-8")
            + "\nReference solutions:\n$REFERENCES\n",
            encoding="utf-8",
            newline="\n",
        )
        (custom_prompts / "p3_code_cpp17_grounded.txt").write_text(
            (custom_prompts / "p3_code_cpp17.txt").read_text(encoding="utf-8")
            + "\nReference solutions:\n$REFERENCES\n",
            encoding="utf-8",
            newline="\n",
        )
        env = self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it")
        for r1_on in (False, True):
            for h1_on in (False, True):
                with self.subTest(r1_on=r1_on, h1_on=h1_on):
                    llm = Mock()
                    llm.chat.side_effect = [
                        json.dumps([SAMPLE_APPROACHES[0]]),
                        _cpp_fence("r0"),
                        _cpp_fence("r1_ac"),
                    ]
                    judge = Mock()
                    judge.evaluate.side_effect = [
                        summarize([CaseResult("1", "WA", "0\n", "", 4)]),
                        summarize([CaseResult("1", "AC", "10\n", "", 4)]),
                    ]
                    provider = FakeReferenceProvider() if r1_on else None
                    n_refs = 2 if r1_on else 0
                    run_dir = self.root / f"matrix_r1_{int(r1_on)}_h1_{int(h1_on)}"
                    pilot = self._make_pilot(
                        run_dir,
                        llm=llm,
                        judge=judge,
                        harness=h1_on,
                        feedback="verdict_only" if h1_on else None,
                        rounds=1,
                        reference_provider=provider,
                        references_n=n_refs,
                        prompts_dir=custom_prompts,
                    )
                    steps = ["P1", "P2", "P3", "PH"] if h1_on else ["P1", "P2", "P3"]
                    with patch.dict("os.environ", env, clear=True):
                        pilot.run(steps)

                    manifest = json.loads(
                        (run_dir / "manifest.json").read_text(encoding="utf-8")
                    )
                    export_manifest = json.loads(
                        (run_dir / "codes_export.manifest.json").read_text(
                            encoding="utf-8"
                        )
                    )
                    exported = read_jsonl(run_dir / "codes_export.jsonl")
                    self.assertEqual(len(exported), 1)
                    self.assertEqual(set(exported[0].keys()), EXPECTED_EXPORT_KEYS)

                    if r1_on:
                        self.assertTrue(
                            manifest["prompt_version"]["P2"].startswith(
                                "p2_approaches_grounded@"
                            )
                        )
                        self.assertTrue(
                            manifest["prompt_version"]["P3"].startswith(
                                "p3_code_cpp17_grounded@"
                            )
                        )
                        self.assertEqual(manifest["reference_provider"], "fake-jsonl")
                        self.assertEqual(
                            export_manifest["reference_provider"], "fake-jsonl"
                        )
                    else:
                        self.assertEqual(
                            manifest["prompt_version"]["P2"],
                            BASELINE_PROMPT_VERSIONS_DD37AC1["p2_approaches"],
                        )
                        self.assertEqual(
                            manifest["prompt_version"]["P3"],
                            BASELINE_PROMPT_VERSIONS_DD37AC1["p3_code_cpp17"],
                        )
                        self.assertNotIn("reference_provider", manifest)
                        self.assertIsNone(export_manifest["reference_provider"])

                    if h1_on:
                        self.assertEqual(
                            manifest["prompt_version"]["PH"], self.expected_repair_pv
                        )
                        self.assertEqual(manifest["feedback_mode"], "verdict_only")
                        self.assertTrue(export_manifest["harness_enabled"])
                        self.assertEqual(
                            export_manifest["feedback_mode"], "verdict_only"
                        )
                        self.assertIsNotNone(export_manifest["harness_config_sha"])
                        self.assertEqual(
                            exported[0]["prompt_version"], self.expected_repair_pv
                        )
                    else:
                        self.assertNotIn("PH", manifest["prompt_version"])
                        self.assertNotIn("feedback_mode", manifest)
                        self.assertFalse(export_manifest["harness_enabled"])
                        self.assertIsNone(export_manifest["feedback_mode"])
                        self.assertIsNone(export_manifest["harness_config_sha"])
                        self.assertEqual(
                            exported[0]["prompt_version"],
                            manifest["prompt_version"]["P3"],
                        )

    def test_python3_repair_template_and_ce_verdict_to_ac(self) -> None:
        py_repair_template = (REPO_ROOT / "codegen/prompts/p3_repair.txt").read_text(
            encoding="utf-8"
        )
        expected_py_repair_pv = (
            "p3_repair@"
            + hashlib.sha256(py_repair_template.encode("utf-8")).hexdigest()[:12]
        )
        llm = Mock()
        llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            "```python\nprint('ce')\n```",
            "```python\nprint(10)\n```",
        ]
        judge = Mock()
        from codegen.judge.http_client import JudgeResult

        judge.evaluate.side_effect = [
            JudgeResult(
                # JudgeResult.verdict is Literal["AC","WA","RE","TLE"] in http_client; H1 also handles "CE".
                verdict="CE",  # type: ignore[arg-type]
                counts={"AC": 0, "WA": 0, "RE": 0, "TLE": 0, "CE": 1},
                results=[],
                is_mock=False,
            ),
            summarize([CaseResult("1", "AC", "10\n", "", 3)]),
        ]
        run_dir = self.root / "run_py_ce"
        pilot = Pilot(
            self.snapshot_dir,
            run_dir,
            PilotOptions(
                approaches=1,
                problem_source="eval-snapshot",
                eval_snapshot_dir=str(self.snapshot_dir),
                language="python3",
                harness=True,
                harness_rounds=1,
                harness_feedback="failing_test",
            ),
            llm=llm,
            judge=judge,
            clock=self.clock,
        )
        env = self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it")
        with patch.dict("os.environ", env, clear=True):
            pilot.run(["P1", "P2", "P3", "PH"])

        rows = read_jsonl(run_dir / "harness.jsonl")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["verdict"], "CE")
        self.assertIsNone(rows[0]["failing_test_id"])
        self.assertEqual(rows[1]["verdict"], "AC")
        self.assertEqual(rows[1]["prompt_version"], expected_py_repair_pv)
        exported = read_jsonl(run_dir / "codes_export.jsonl")
        self.assertEqual(exported[0]["language"], "python3")
        self.assertEqual(exported[0]["source"], "print(10)\n")
        self.assertEqual(exported[0]["prompt_version"], expected_py_repair_pv)

    def test_ph_uses_vllm_provenance_across_repair_rounds(self) -> None:
        llm = Mock()
        llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            _cpp_fence("r0_wa"),
            _cpp_fence("r1_ac"),
        ]
        judge = Mock()
        judge.evaluate.side_effect = [
            summarize([CaseResult("1", "WA", "0\n", "", 3)]),
            summarize([CaseResult("1", "AC", "10\n", "", 3)]),
        ]
        run_dir = self.root / "run_ph_vllm"
        pilot = self._make_pilot(run_dir, llm=llm, judge=judge, rounds=2)
        env = self._clean_env(
            LLM_PROVIDER="vllm",
            LLM_API_STYLE="openai",
            LLM_MODEL="Qwen/Qwen2.5-Coder-32B-Instruct",
            LLM_MODEL_REVISION="deadbeef1234",
            LLM_QUANTIZATION="awq",
            LLM_URL="http://127.0.0.1:8000",
        )
        with patch.dict("os.environ", env, clear=True):
            pilot.run(["P1", "P2", "P3", "PH"])

        expected_rev = "Qwen/Qwen2.5-Coder-32B-Instruct@deadbeef1234"
        rows = read_jsonl(run_dir / "harness.jsonl")
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["serving_mode"], "self-hosted-vllm")
            self.assertEqual(row["revision"], expected_rev)
        exported = read_jsonl(run_dir / "codes_export.jsonl")
        self.assertEqual(exported[0]["serving_mode"], "self-hosted-vllm")
        self.assertEqual(exported[0]["revision"], expected_rev)

    def test_ph_judge_input_invalid_continues_next_problem(self) -> None:
        _write_snapshot(
            self.snapshot_dir,
            problems=[
                {
                    "id": "1263/C",
                    "contest_id": "1263",
                    "contest_start": 1340000000,
                    "rating": 1400,
                    "statement": "Problem 1\n",
                    "time_limit": 1.0,
                    "memory_limit": 256,
                    "tests": [{"input": "1\n", "output": "x" * 1000001}],
                },
                {
                    "id": "200/B",
                    "contest_id": "200",
                    "contest_start": 1340000000,
                    "rating": 1000,
                    "statement": "Problem 2\n",
                    "time_limit": 1.0,
                    "memory_limit": 256,
                    "tests": [{"input": "1\n", "output": "1\n"}],
                },
            ],
            selection_ids=["1263/C", "200/B"],
        )
        llm = Mock()
        llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            json.dumps([SAMPLE_APPROACHES[0]]),
            _cpp_fence("p1_r0"),
            _cpp_fence("p2_r0"),
        ]

        def eval_side_effect(
            source: str,
            language: str,
            tests: object,
            time_limit_ms: int,
            memory_limit_mb: int,
        ) -> object:
            for t in tests:  # type: ignore[attr-defined]
                if len(t.expected_output) > 1000000:
                    raise ValueError(
                        "Test input/output must be strings of at most 1000000 characters"
                    )
            return summarize([CaseResult("1", "AC", "1\n", "", 3)])

        judge = Mock()
        judge.evaluate.side_effect = eval_side_effect
        run_dir = self.root / "run_judge_input_invalid"
        pilot = self._make_pilot(run_dir, llm=llm, judge=judge, rounds=2)
        env = self._clean_env(LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it")
        with patch.dict("os.environ", env, clear=True):
            pilot.run(["P1", "P2", "P3", "PH"])

        rows = read_jsonl(run_dir / "harness.jsonl")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["problem_id"], "1263/C")
        self.assertEqual(rows[0]["error"], "judge_input_invalid")
        self.assertIsNone(rows[0]["verdict"])
        self.assertEqual(
            rows[0]["counts"],
            {"AC": 0, "WA": 0, "CE": 0, "RE": 0, "TLE": 0, "MLE": 0, "OLE": 0},
        )
        self.assertEqual(rows[1]["problem_id"], "200/B")
        self.assertIsNone(rows[1]["error"])
        self.assertEqual(rows[1]["verdict"], "AC")
        self.assertEqual(len(read_jsonl(run_dir / "codes_export.jsonl")), 2)

    def test_ce_with_compile_error_and_mle_ole_enter_repair_loop(self) -> None:
        from codegen.judge.http_client import VERDICTS, JudgeResult

        for feedback_mode in ("verdict_only", "failing_test"):
            with self.subTest(feedback_mode=feedback_mode):
                long_ce = "error: missing ';' at line 42\n" + ("E" * 400)
                llm = Mock()
                llm.chat.side_effect = [
                    json.dumps([SAMPLE_APPROACHES[0]]),
                    _cpp_fence("r0_ce"),
                    _cpp_fence("r1_mle"),
                    _cpp_fence("r2_ac"),
                ]
                judge = Mock()
                judge.evaluate.side_effect = [
                    JudgeResult(
                        verdict="CE",
                        counts={
                            "AC": 0,
                            "WA": 0,
                            "CE": 2,
                            "RE": 0,
                            "TLE": 0,
                            "MLE": 0,
                            "OLE": 0,
                        },
                        results=[
                            CaseResult("1", "CE", "", "compilation failed", 0),
                            CaseResult("2", "CE", "", "compilation failed", 0),
                        ],
                        compile_error=long_ce,
                    ),
                    summarize([CaseResult("1", "MLE", "", "Killed\n", 500)]),
                    summarize([CaseResult("1", "AC", "10\n", "", 3)]),
                ]
                run_dir = self.root / f"run_ce_mle_{feedback_mode}"
                pilot = self._make_pilot(
                    run_dir,
                    llm=llm,
                    judge=judge,
                    feedback=feedback_mode,
                    rounds=2,
                    max_chars=180,
                )
                env = self._clean_env(
                    LLM_API_STYLE="gemini", LLM_MODEL="gemma-4-31b-it"
                )
                with patch.dict("os.environ", env, clear=True):
                    pilot.run(["P1", "P2", "P3", "PH"])

                rows = read_jsonl(run_dir / "harness.jsonl")
                self.assertEqual([r["verdict"] for r in rows], ["CE", "MLE", "AC"])
                for r in rows:
                    self.assertEqual(set(r["counts"].keys()), set(VERDICTS))

                # Round 1 repair prompt contains compileError (and clipped to max_feedback_chars=180).
                r1_prompt = llm.chat.call_args_list[2].args[0]
                self.assertIn("missing ';' at line 42", r1_prompt)
                self.assertNotIn("E" * 200, r1_prompt)

    def test_ph_requires_judge_host_records_provenance_and_blocks_host_mismatch_resume(
        self,
    ) -> None:
        import io

        run_dir = self.root / "run_ph_judge_host"
        llm = Mock()
        llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            f"```cpp\n{_cpp_code('r0')}\n```",
        ]
        # 1. Missing JUDGE_HOST with real HTTP judge fails fast.
        pilot_missing = self._make_pilot(
            run_dir,
            llm=llm,
            judge=None,
            feedback="verdict_only",
            rounds=1,
        )
        env_no_host = self._clean_env(
            LLM_API_STYLE="gemini",
            LLM_MODEL="gemma-4-31b-it",
            JUDGE_URL="http://judge.test",
            JUDGE_API_KEY="fake-key",
        )
        with patch.dict("os.environ", env_no_host, clear=True):
            with self.assertRaisesRegex(JudgeConfigError, "JUDGE_HOST"):
                pilot_missing.run(["P1", "P2", "P3", "PH"])
        self.assertFalse((run_dir / "manifest.json").exists())

        # 2. Real HTTP judge with JUDGE_HOST records judge_host + judge_contract_version
        #    in manifest.json and codes_export.manifest.json, leaving codes_export.jsonl at 14 keys.
        def fake_v11_urlopen(request: object, **kwargs: object) -> io.BytesIO:
            body = json.loads(request.data)  # type: ignore[attr-defined]
            return io.BytesIO(
                json.dumps(
                    {
                        "mode": "ONLINE_JUDGE",
                        "contractVersion": "1.1",
                        "verdict": "AC",
                        "results": [
                            {
                                "id": item["id"],
                                "verdict": "AC",
                                "stdout": item["expected_output"],
                                "stderr": "",
                                "elapsedMs": 4,
                            }
                            for item in body["tests"]
                        ],
                    }
                ).encode("utf-8")
            )

        pilot_ok = self._make_pilot(
            run_dir,
            llm=llm,
            judge=None,
            feedback="verdict_only",
            rounds=1,
        )
        env_a6000 = self._clean_env(
            LLM_API_STYLE="gemini",
            LLM_MODEL="gemma-4-31b-it",
            JUDGE_URL="http://judge.test",
            JUDGE_API_KEY="fake-key",
            JUDGE_HOST="a6000",
        )
        with (
            patch.dict("os.environ", env_a6000, clear=True),
            patch(
                "codegen.judge.http_client.urllib.request.urlopen",
                side_effect=fake_v11_urlopen,
            ),
        ):
            pilot_ok.run(["P1", "P2", "P3", "PH"])

        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["judge_host"], "a6000")
        self.assertEqual(manifest["judge_contract_version"], "1.1")
        export_manifest = json.loads(
            (run_dir / "codes_export.manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(export_manifest["judge_host"], "a6000")
        self.assertEqual(export_manifest["judge_contract_version"], "1.1")
        exported = read_jsonl(run_dir / "codes_export.jsonl")
        self.assertEqual(len(exported), 1)
        self.assertEqual(set(exported[0].keys()), EXPECTED_EXPORT_KEYS)
        self.assertEqual(len(exported[0].keys()), 14)

        # 3. Resume with a different JUDGE_HOST fails without touching artifacts.
        manifest_before = (run_dir / "manifest.json").read_bytes()
        export_before = (run_dir / "codes_export.manifest.json").read_bytes()
        pilot_mismatch = self._make_pilot(
            run_dir,
            llm=llm,
            judge=None,
            feedback="verdict_only",
            rounds=1,
        )
        env_gpu3 = {**env_a6000, "JUDGE_HOST": "gpu3"}
        with patch.dict("os.environ", env_gpu3, clear=True):
            with self.assertRaisesRegex(JudgeConfigError, "judge_host"):
                pilot_mismatch.run(["PH"])
        self.assertEqual((run_dir / "manifest.json").read_bytes(), manifest_before)
        self.assertEqual(
            (run_dir / "codes_export.manifest.json").read_bytes(), export_before
        )


if __name__ == "__main__":
    unittest.main()
