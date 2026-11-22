"""Offline tests for CodegenFacade (lane C port, T1, T3: no network)."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

from pydantic import ValidationError

from codegen.facade import (
    ApproachRequest,
    ApproachResult,
    CodegenFacade,
    FacadeConfig,
    InvalidProblem,
    JudgeUnavailable,
    LLMUnavailable,
    QuotaExhausted,
    StorageUnavailable,
)
from codegen.grounding import GroundingConfigError, NullReferenceProvider
from codegen.harness import HarnessConfig
from codegen.judge.http_client import CaseResult, JudgeError, JudgeTest, summarize
from codegen.llm.budget import BudgetStop
from codegen.llm.client import (
    LLMClient,
    LLMFinishError,
    LLMResponseError,
    LLMTransportError,
)
from config.settings import REPO_ROOT
from tests.test_baseline import SAMPLE_APPROACHES
from tests.test_grounding_port import (
    BASELINE_PROMPT_VERSIONS_DD37AC1,
    FakeReferenceProvider,
)


def _cpp_fence(tag: str) -> str:
    return f"```cpp\n// {tag}\n#include <iostream>\nint main() {{ return 0; }}\n```"


class CodegenFacadeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = lambda: datetime(2026, 11, 19, 10, 0, tzinfo=UTC)
        self.llm = Mock()
        self.llm.raw_output_dir = Path("runs/facade_test")
        self.llm.current_step = "unassigned"
        self.judge = Mock()

    def test_generate_approaches_without_harness_or_grounding(self) -> None:
        self.llm.chat.side_effect = [
            json.dumps(SAMPLE_APPROACHES[:2]),
            _cpp_fence("a1_p3"),
            _cpp_fence("a2_p3"),
        ]
        facade = CodegenFacade(
            self.llm,
            self.judge,
            None,
            FacadeConfig(
                language="cpp17",
                approaches=2,
                model_id="gemma-4-31b-it",
                api_style="gemini",
            ),
            clock=self.clock,
        )
        request = ApproachRequest(
            problem_id="1263/C",
            title="Everyone is a Winner!",
            statement="Find all possible quotient values.",
            time_limit_ms=1500,
            memory_limit_mb=256,
        )
        result = facade.generate_approaches(request)

        self.assertIsInstance(result, ApproachResult)
        self.assertEqual(result.problem_id, "1263/C")
        self.assertEqual(result.language, "cpp17")
        self.assertEqual(result.model_id, "gemma-4-31b-it")
        self.assertEqual(result.revision, "gemma-4-31b-it@2026-11-19")
        self.assertEqual(result.serving_mode, "api")
        self.assertEqual(
            result.prompt_version["P2"],
            BASELINE_PROMPT_VERSIONS_DD37AC1["p2_approaches"],
        )
        self.assertEqual(
            result.prompt_version["P3"],
            BASELINE_PROMPT_VERSIONS_DD37AC1["p3_code_cpp17"],
        )
        self.assertEqual(len(result.approaches), 2)
        self.assertEqual(result.approaches[0].approach_id, "A1")
        self.assertEqual(result.approaches[0].rounds, [])
        self.assertIsNone(result.approaches[0].verdict)
        self.assertIn("a1_p3", result.approaches[0].code or "")
        self.judge.evaluate.assert_not_called()

    def test_generate_approaches_with_h1_and_r1_enabled(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        custom_prompts = Path(directory.name) / "prompts"
        shutil.copytree(REPO_ROOT / "codegen/prompts", custom_prompts)
        (custom_prompts / "p2_approaches_grounded.txt").write_text(
            (custom_prompts / "p2_approaches.txt").read_text(encoding="utf-8")
            + "\nRefs:\n$REFERENCES\n",
            encoding="utf-8",
            newline="\n",
        )
        (custom_prompts / "p3_code_cpp17_grounded.txt").write_text(
            (custom_prompts / "p3_code_cpp17.txt").read_text(encoding="utf-8")
            + "\nRefs:\n$REFERENCES\n",
            encoding="utf-8",
            newline="\n",
        )
        self.llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            _cpp_fence("a1_r0_wa"),
            _cpp_fence("a1_r1_ac"),
        ]
        self.judge.evaluate.side_effect = [
            summarize([CaseResult("1", "WA", "0\n", "", 5)]),
            summarize([CaseResult("1", "AC", "10\n", "", 4)]),
        ]
        provider = FakeReferenceProvider()
        facade = CodegenFacade(
            self.llm,
            self.judge,
            provider,
            FacadeConfig(
                language="cpp17",
                approaches=1,
                harness_enabled=True,
                harness=HarnessConfig(feedback="failing_test", max_repair_rounds=2),
                references_n=2,
                prompts_dir=custom_prompts,
            ),
            clock=self.clock,
        )
        request = ApproachRequest(
            problem_id="200/B",
            statement="Compute average percentage.",
            tests=[JudgeTest("1", "1\n10\n", "10\n")],
        )
        result = facade.generate_approaches(request)

        self.assertEqual(len(result.approaches), 1)
        item = result.approaches[0]
        self.assertEqual(item.verdict, "AC")
        self.assertIn("a1_r1_ac", item.code or "")
        self.assertEqual(len(item.rounds), 2)
        self.assertEqual(item.rounds[0].round, 0)
        self.assertEqual(item.rounds[0].verdict, "WA")
        self.assertEqual(item.rounds[1].round, 1)
        self.assertEqual(item.rounds[1].verdict, "AC")
        self.assertTrue(item.prompt_version.startswith("p3_repair_cpp17@"))
        self.assertEqual(result.reference_provider, "fake-jsonl")
        self.assertEqual(result.reference_ids, ["sub-200-1", "sub-200-2"])

    def test_facade_maps_domain_exceptions_for_lane_c(self) -> None:
        # 1. InvalidProblem on bad request payloads or missing tests when H1 is active.
        with self.assertRaises(InvalidProblem):
            ApproachRequest(problem_id="", statement="valid")
        with self.assertRaises(InvalidProblem):
            ApproachRequest(problem_id="1/A", statement="   ")
        with self.assertRaises(InvalidProblem):
            ApproachRequest(problem_id="1/A", statement="ok", time_limit_ms=0)

        facade_h1 = CodegenFacade(
            self.llm,
            self.judge,
            None,
            HarnessConfig(feedback="verdict_only", max_repair_rounds=1),
            clock=self.clock,
        )
        with self.assertRaises(InvalidProblem):
            facade_h1.generate_approaches(
                ApproachRequest(problem_id="1/A", statement="No tests supplied")
            )

        # 2. JudgeUnavailable when judge is missing or raises JudgeError.
        facade_no_judge = CodegenFacade(
            self.llm,
            None,
            None,
            HarnessConfig(feedback="verdict_only", max_repair_rounds=1),
            clock=self.clock,
        )
        with self.assertRaises(JudgeUnavailable):
            facade_no_judge.generate_approaches(
                ApproachRequest(
                    problem_id="1/A",
                    statement="Has test",
                    tests=[{"id": "1", "input": "1\n", "output": "1\n"}],
                )
            )

        self.llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            _cpp_fence("r0"),
        ]
        self.judge.evaluate.side_effect = JudgeError("Judge HTTP 502")
        facade_judge_err = CodegenFacade(
            self.llm,
            self.judge,
            None,
            FacadeConfig(
                approaches=1,
                harness_enabled=True,
                harness=HarnessConfig(feedback="verdict_only", max_repair_rounds=1),
            ),
            clock=self.clock,
        )
        with self.assertRaises(JudgeUnavailable):
            facade_judge_err.generate_approaches(
                ApproachRequest(
                    problem_id="1/A",
                    statement="Has test",
                    tests=[{"id": "1", "input": "1\n", "output": "1\n"}],
                )
            )

        # 3. LLMUnavailable on LLM transport or malformed P2/P3 output.
        self.llm.chat.side_effect = LLMTransportError("LLM HTTP 503", status=503)
        with self.assertRaises(LLMUnavailable):
            facade_judge_err.generate_approaches(
                ApproachRequest(
                    problem_id="1/A",
                    statement="Has test",
                    tests=[{"id": "1", "input": "1\n", "output": "1\n"}],
                )
            )

        # 4. QuotaExhausted on BudgetStop.
        self.llm.chat.side_effect = BudgetStop("daily token quota exceeded")
        with self.assertRaises(QuotaExhausted):
            facade_judge_err.generate_approaches(
                ApproachRequest(
                    problem_id="1/A",
                    statement="Has test",
                    tests=[{"id": "1", "input": "1\n", "output": "1\n"}],
                )
            )

    def test_facade_vllm_provenance_and_shared_round_revision(self) -> None:
        self.llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            _cpp_fence("vllm_r0"),
            _cpp_fence("vllm_r1"),
        ]
        self.judge.evaluate.side_effect = [
            summarize([CaseResult("1", "WA", "0\n", "", 5)]),
            summarize([CaseResult("1", "AC", "10\n", "", 4)]),
        ]
        cfg = FacadeConfig(
            language="cpp17",
            approaches=1,
            model_id="Qwen/Qwen2.5-Coder-32B-Instruct",
            api_style="openai",
            provider="vllm",
            model_revision="9e556afc4421",
            quantization="awq",
            harness_enabled=True,
            harness=HarnessConfig(feedback="verdict_only", max_repair_rounds=1),
        )
        facade = CodegenFacade(self.llm, self.judge, None, cfg, clock=self.clock)
        result = facade.generate_approaches(
            ApproachRequest(
                problem_id="200/B",
                statement="Compute average percentage.",
                tests=[JudgeTest("1", "1\n10\n", "10\n")],
            )
        )
        expected_rev = "Qwen/Qwen2.5-Coder-32B-Instruct@9e556afc4421"
        self.assertEqual(result.serving_mode, "self-hosted-vllm")
        self.assertEqual(result.revision, expected_rev)
        item = result.approaches[0]
        self.assertEqual(item.serving_mode, "self-hosted-vllm")
        self.assertEqual(item.revision, expected_rev)
        self.assertEqual(len(item.rounds), 2)
        for rnd in item.rounds:
            self.assertEqual(rnd.serving_mode, "self-hosted-vllm")
            self.assertEqual(rnd.revision, expected_rev)

        for bad_kwargs in (
            {"provider": "vllm", "api_style": "openai", "quantization": "awq"},
            {"provider": "vllm", "api_style": "openai", "model_revision": "abc123"},
            {"provider": "unknown-host", "api_style": "openai"},
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises(ValidationError):
                    FacadeConfig(**bad_kwargs)  # type: ignore[arg-type]

    def test_facade_rejects_null_reference_provider_when_references_requested(
        self,
    ) -> None:
        facade_default = CodegenFacade(
            self.llm,
            self.judge,
            None,
            FacadeConfig(references_n=2),
            clock=self.clock,
        )
        with self.assertRaises(GroundingConfigError):
            facade_default.generate_approaches(
                ApproachRequest(problem_id="1/A", statement="Compute x.")
            )

        facade_explicit_null = CodegenFacade(
            self.llm,
            self.judge,
            NullReferenceProvider(),
            FacadeConfig(references_n=0),
            clock=self.clock,
        )
        with self.assertRaises(GroundingConfigError):
            facade_explicit_null.generate_approaches(
                ApproachRequest(
                    problem_id="1/A", statement="Compute x.", references_n=1
                )
            )
        self.llm.chat.assert_not_called()

    def test_local_oserror_raises_storage_unavailable_not_llm_unavailable(
        self,
    ) -> None:
        base_cfg = FacadeConfig(approaches=1)
        req = ApproachRequest(problem_id="1/A", statement="Compute x.")

        # P2 local write PermissionError -> StorageUnavailable.
        self.llm.chat.side_effect = PermissionError(
            "[Errno 13] Permission denied: '/app/runs/raw/p2.response.txt'"
        )
        facade = CodegenFacade(self.llm, None, None, base_cfg, clock=self.clock)
        with self.assertRaises(StorageUnavailable) as ctx:
            facade.generate_approaches(req)
        self.assertNotIsInstance(ctx.exception, LLMUnavailable)

        # P3 local write PermissionError -> StorageUnavailable.
        self.llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            PermissionError("Permission denied writing p3 raw log"),
        ]
        with self.assertRaises(StorageUnavailable):
            facade.generate_approaches(req)

        # H1 repair local write PermissionError -> StorageUnavailable.
        self.llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            _cpp_fence("r0"),
            PermissionError("Permission denied writing repair raw log"),
        ]
        self.judge.evaluate.return_value = summarize(
            [CaseResult("1", "WA", "0\n", "", 3)]
        )
        harness_facade = CodegenFacade(
            self.llm,
            self.judge,
            None,
            FacadeConfig(
                language="cpp17",
                approaches=1,
                harness_enabled=True,
                harness=HarnessConfig(feedback="verdict_only", max_repair_rounds=1),
            ),
            clock=self.clock,
        )
        with self.assertRaises(StorageUnavailable):
            harness_facade.generate_approaches(
                ApproachRequest(
                    problem_id="1/A",
                    statement="Has test",
                    tests=[JudgeTest("1", "1\n", "1\n")],
                )
            )

        # Real LLMClient failing while creating raw_output_dir raises StorageUnavailable.
        with tempfile.TemporaryDirectory() as tmp:
            blocked_path = Path(tmp) / "not_a_dir"
            blocked_path.write_text("file blocking mkdir", encoding="utf-8")
            real_llm = LLMClient(
                url="https://example.invalid",
                model="gemma-4-31b-it",
                api_style="gemini",
                api_key="test-key",
                raw_output_dir=blocked_path,
            )
            real_facade = CodegenFacade(
                real_llm, None, None, base_cfg, clock=self.clock
            )
            with self.assertRaises(StorageUnavailable):
                real_facade.generate_approaches(req)

            # Unreadable/missing prompt directory raises StorageUnavailable.
            missing_prompts_facade = CodegenFacade(
                self.llm,
                None,
                None,
                FacadeConfig(approaches=1, prompts_dir=Path(tmp) / "missing_prompts"),
                clock=self.clock,
            )
            with self.assertRaises(StorageUnavailable):
                missing_prompts_facade.generate_approaches(req)

    def test_llm_and_parse_errors_map_to_llm_unavailable_while_nonparse_value_error_propagates(
        self,
    ) -> None:
        facade = CodegenFacade(
            self.llm, None, None, FacadeConfig(approaches=1), clock=self.clock
        )
        req = ApproachRequest(problem_id="1/A", statement="Compute x.")

        # P2 invalid JSON and schema mismatch -> LLMUnavailable.
        for bad_p2 in ("not-json-at-all", json.dumps([{"name": "incomplete"}])):
            with self.subTest(bad_p2=bad_p2):
                self.llm.chat.side_effect = [bad_p2]
                with self.assertRaises(LLMUnavailable):
                    facade.generate_approaches(req)

        # P2 LLMResponseError and LLMFinishError -> LLMUnavailable.
        for err in (
            LLMResponseError("bad envelope"),
            LLMFinishError("finishReason=MAX_TOKENS"),
        ):
            with self.subTest(err=type(err).__name__):
                self.llm.chat.side_effect = err
                with self.assertRaises(LLMUnavailable):
                    facade.generate_approaches(req)

        # P3 CodeExtractionError -> LLMUnavailable.
        self.llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            "no code block here",
        ]
        with self.assertRaises(LLMUnavailable):
            facade.generate_approaches(req)

        # Non-parse ValueError in P2, P3, and H1 must NOT be swallowed as LLMUnavailable.
        self.llm.chat.side_effect = ValueError("internal non-parse bug in P2")
        with self.assertRaisesRegex(ValueError, "internal non-parse bug in P2"):
            facade.generate_approaches(req)

        self.llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            ValueError("internal non-parse bug in P3"),
        ]
        with self.assertRaisesRegex(ValueError, "internal non-parse bug in P3"):
            facade.generate_approaches(req)

        self.judge.evaluate.return_value = summarize(
            [CaseResult("1", "WA", "0\n", "", 3)]
        )
        harness_facade = CodegenFacade(
            self.llm,
            self.judge,
            None,
            FacadeConfig(
                language="cpp17",
                approaches=1,
                harness_enabled=True,
                harness=HarnessConfig(feedback="verdict_only", max_repair_rounds=1),
            ),
            clock=self.clock,
        )
        self.llm.chat.side_effect = [
            json.dumps([SAMPLE_APPROACHES[0]]),
            _cpp_fence("r0"),
            ValueError("internal non-parse bug in PH"),
        ]
        with self.assertRaisesRegex(ValueError, "internal non-parse bug in PH"):
            harness_facade.generate_approaches(
                ApproachRequest(
                    problem_id="1/A",
                    statement="Has test",
                    tests=[JudgeTest("1", "1\n", "1\n")],
                )
            )

    def test_facade_p2_json_mode_schema_vs_off_and_validation(self) -> None:
        import io
        from unittest.mock import patch

        from config.settings import SettingsError, strip_schema_keywords

        class _FakeHTTPResponse(io.BytesIO):
            status = 200
            headers: dict[str, str] = {}

        def openai_reply(content: str) -> _FakeHTTPResponse:
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": content},
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 12,
                            "completion_tokens": 8,
                            "total_tokens": 20,
                        },
                    }
                ).encode("utf-8")
            )

        openai_cfg = FacadeConfig(
            language="cpp17",
            approaches=1,
            model_id="google/gemma-4-31B-it",
            api_style="openai",
            provider="vllm",
            model_revision="0def573f1183891a2c86e0261db7291dd1545400",
            quantization="fp8-w8a16-marlin",
        )
        req = ApproachRequest(problem_id="232/B", statement="Compute ways.")

        # 1. json_mode="schema" sends response_format json_schema with uniqueItems stripped on wire.
        with tempfile.TemporaryDirectory() as tmp:
            sent_schema: list[dict[str, object]] = []
            replies_schema = iter(
                [json.dumps([SAMPLE_APPROACHES[0]]), _cpp_fence("schema_ok")]
            )

            def fake_open_schema(
                request: object, timeout: object = None
            ) -> _FakeHTTPResponse:
                sent_schema.append(
                    json.loads(request.data.decode("utf-8"))  # type: ignore[attr-defined]
                )
                return openai_reply(next(replies_schema))

            client_schema = LLMClient(
                url="http://vllm.test/v1",
                model="google/gemma-4-31B-it",
                api_style="openai",
                api_key="test-key",
                raw_output_dir=Path(tmp) / "raw_schema",
                json_mode="schema",
            )
            facade_schema = CodegenFacade(
                client_schema, None, None, openai_cfg, clock=self.clock
            )
            with patch(
                "codegen.llm.client.urllib.request.urlopen",
                side_effect=fake_open_schema,
            ):
                result_schema = facade_schema.generate_approaches(req)

            self.assertEqual(len(result_schema.approaches), 1)
            self.assertEqual(len(sent_schema), 2)
            expected_p2_schema = {
                **facade_schema.schemas["approach"],
                "minItems": 1,
                "maxItems": 1,
            }
            expected_wire = strip_schema_keywords(expected_p2_schema, ("uniqueItems",))
            self.assertEqual(
                sent_schema[0]["response_format"],
                {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "approach",
                        "strict": True,
                        "schema": expected_wire,
                    },
                },
            )
            self.assertNotIn(
                '"uniqueItems"', json.dumps(sent_schema[0]["response_format"])
            )
            self.assertIn(
                '"uniqueItems"', json.dumps(facade_schema.schemas["approach"])
            )
            self.assertNotIn("response_format", sent_schema[1])

            # 2. Duplicate requiredConcepts still fails original-schema validation -> LLMUnavailable, 1 attempt.
            dup_approach = {
                **SAMPLE_APPROACHES[0],
                "requiredConcepts": ["greedy", "greedy"],
            }
            dup_calls = 0

            def fake_open_dup(
                request: object, timeout: object = None
            ) -> _FakeHTTPResponse:
                nonlocal dup_calls
                dup_calls += 1
                return openai_reply(json.dumps([dup_approach]))

            with patch(
                "codegen.llm.client.urllib.request.urlopen",
                side_effect=fake_open_dup,
            ):
                with self.assertRaises(LLMUnavailable):
                    facade_schema.generate_approaches(req)
            self.assertEqual(dup_calls, 1)

            # 3. json_mode="off" keeps exact payload without response_format.
            sent_off: list[dict[str, object]] = []
            replies_off = iter(
                [json.dumps([SAMPLE_APPROACHES[0]]), _cpp_fence("off_ok")]
            )

            def fake_open_off(
                request: object, timeout: object = None
            ) -> _FakeHTTPResponse:
                sent_off.append(
                    json.loads(request.data.decode("utf-8"))  # type: ignore[attr-defined]
                )
                return openai_reply(next(replies_off))

            client_off = LLMClient(
                url="http://vllm.test/v1",
                model="google/gemma-4-31B-it",
                api_style="openai",
                api_key="test-key",
                raw_output_dir=Path(tmp) / "raw_off",
                json_mode="off",
            )
            facade_off = CodegenFacade(
                client_off, None, None, openai_cfg, clock=self.clock
            )
            with patch(
                "codegen.llm.client.urllib.request.urlopen",
                side_effect=fake_open_off,
            ):
                result_off = facade_off.generate_approaches(req)

            self.assertEqual(len(result_off.approaches), 1)
            self.assertEqual(len(sent_off), 2)
            self.assertNotIn("response_format", sent_off[0])
            self.assertNotIn("response_format", sent_off[1])

        # 4. Misconfigured non-openai client with json_mode="schema" fails fast with SettingsError.
        bad_client = Mock()
        bad_client.json_mode = "schema"
        bad_client.api_style = "gemini"
        bad_facade = CodegenFacade(
            bad_client,
            None,
            None,
            FacadeConfig(approaches=1, api_style="gemini", model_id="gemma-4-31b-it"),
            clock=self.clock,
        )
        with self.assertRaises(SettingsError):
            bad_facade.generate_approaches(req)


if __name__ == "__main__":
    unittest.main()
