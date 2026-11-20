import io
import json
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from jsonschema import Draft202012Validator

from codegen.judge.http_client import (
    DEFAULT_BUSY_MAX_WAIT_SECONDS,
    DEFAULT_MAX_REQUEST_BYTES,
    DEFAULT_MAX_TEST_BYTES,
    VERDICTS,
    CaseResult,
    HTTPJudgeClient,
    JudgeConfigError,
    JudgeError,
    JudgeTest,
    MockJudgeClient,
    clamp_limits,
    empty_counts,
    resolve_judge_host,
    resolve_judge_mode,
    summarize,
)

FIXTURES = Path(__file__).parent / "fixtures"


def response(rows):
    return io.BytesIO(json.dumps({"mode": "ONLINE_JUDGE", "results": rows}).encode())


def result(test_id, verdict="AC"):
    return {
        "id": test_id,
        "verdict": verdict,
        "stdout": "3\r\n",
        "stderr": "",
        "elapsedMs": 7,
    }


class HTTPJudgeTests(unittest.TestCase):
    def setUp(self):
        opener = patch("codegen.judge.http_client.urllib.request.urlopen")
        self.open = opener.start()
        self.addCleanup(opener.stop)
        sleeper = patch("codegen.judge.http_client.time.sleep")
        self.sleep = sleeper.start()
        self.addCleanup(sleeper.stop)
        self.client = HTTPJudgeClient("http://judge.test", "fake-key")

    def test_verified_sample_and_request_schema(self):
        fixture = json.loads((FIXTURES / "judge_response.json").read_text())
        self.open.return_value = io.BytesIO(json.dumps(fixture).encode())
        tests = [
            JudgeTest("sum-ac", "1 2\r\n", "3\r\n"),
            JudgeTest("sum-wa", "5 5\n", "11\n"),
        ]
        judged = self.client.evaluate("print(1)\r\n", "python3", tests, 1, 99999)
        self.assertEqual(judged.verdict, "WA")
        self.assertEqual(
            judged.counts,
            {"AC": 1, "WA": 1, "CE": 0, "RE": 0, "TLE": 0, "MLE": 0, "OLE": 0},
        )
        request = self.open.call_args.args[0]
        self.assertEqual(request.full_url, "http://judge.test/v1/judge/evaluate")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("X-api-key"), "fake-key")
        body = json.loads(request.data)
        self.assertEqual(body["timeLimitMs"], 50)
        self.assertEqual(body["memoryLimitMb"], 4096)
        self.assertNotIn("\r\n", body["source"])
        self.assertEqual(body["tests"][0]["input_text"], "1 2\n")
        spec = json.loads((FIXTURES / "judge_openapi.json").read_text())
        # Validate the actual transmitted request against the saved live schema.
        schema = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$ref": "#/components/schemas/JudgeRequest",
            "components": spec["components"],
        }
        Draft202012Validator(schema).validate(body)

    def test_batch_limit_200_and_original_order(self):
        tests = [JudgeTest(str(i), "", "") for i in range(401)]

        def send(request, **kwargs):
            batch = json.loads(request.data)["tests"]
            return response([result(test["id"]) for test in reversed(batch)])

        self.open.side_effect = send
        judged = self.client.evaluate("pass", "python3", tests, 1000, 256)
        self.assertEqual(
            [
                len(json.loads(call.args[0].data)["tests"])
                for call in self.open.call_args_list
            ],
            [200, 200, 1],
        )
        self.assertEqual(
            [row.id for row in judged.results], [str(i) for i in range(401)]
        )
        self.assertEqual(judged.verdict, "AC")
        self.assertEqual(judged.counts["AC"], 401)

    def test_source_limit_rejected_without_request(self):
        with self.assertRaisesRegex(ValueError, "65536"):
            self.client.evaluate("x" * 65537, "python3", [], 1000, 256)
        self.open.assert_not_called()

    def test_non_retryable_401_and_422(self):
        for status in (401, 422):
            with self.subTest(status=status):
                self.open.reset_mock()
                self.open.side_effect = urllib.error.HTTPError(
                    "http://judge.test", status, "error", {}, io.BytesIO(b"{}")
                )
                with self.assertRaisesRegex(JudgeError, str(status)):
                    self.client.evaluate(
                        "pass", "python3", [JudgeTest("1", "", "")], 1000, 256
                    )
                self.assertEqual(self.open.call_count, 1)
        self.sleep.assert_not_called()

    def test_network_and_5xx_retry_with_backoff(self):
        self.open.side_effect = [
            urllib.error.URLError("offline"),
            urllib.error.HTTPError("http://judge.test", 503, "error", {}, io.BytesIO()),
            response([result("1")]),
        ]
        judged = self.client.evaluate(
            "pass", "python3", [JudgeTest("1", "", "")], 1000, 256
        )
        self.assertEqual(judged.verdict, "AC")
        self.assertEqual([call.args[0] for call in self.sleep.call_args_list], [1, 2])

    def test_network_retries_bounded(self):
        self.open.side_effect = urllib.error.URLError("offline")
        with self.assertRaises(JudgeError):
            self.client.evaluate("pass", "python3", [JudgeTest("1", "", "")], 1000, 256)
        self.assertEqual(self.open.call_count, 3)

    def test_invalid_batch_response(self):
        for rows in ([], [result("wrong")], [result("1", "UNKNOWN")]):
            with self.subTest(rows=rows):
                self.open.return_value = response(rows)
                with self.assertRaises(JudgeError):
                    self.client.evaluate(
                        "pass", "python3", [JudgeTest("1", "", "")], 1000, 256
                    )

    def test_duplicate_request_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            self.client.evaluate(
                "pass", "python3", [JudgeTest("1", "", "")] * 2, 1000, 256
            )
        self.open.assert_not_called()

    def test_first_error_verdict_and_limits(self):
        rows = [
            CaseResult(str(i), verdict, "", "", 1)
            for i, verdict in enumerate(("AC", "TLE", "WA", "RE"))
        ]
        self.assertEqual(summarize(rows).verdict, "TLE")
        self.assertEqual(clamp_limits(999999, 0), (60000, 32))
        self.assertEqual(clamp_limits(1000, 256), (1000, 256))
        self.assertEqual(summarize([]).verdict, None)

    def test_mock_never_fabricates_ac(self):
        judged = MockJudgeClient().evaluate(
            "pass", "python3", [JudgeTest("1", "", "")], 1000, 256
        )
        self.assertTrue(judged.is_mock)
        self.assertIsNone(judged.verdict)
        self.assertEqual(judged.counts, empty_counts())
        self.assertEqual(sum(judged.counts.values()), 0)
        self.open.assert_not_called()

    def test_v11_live_captured_verdicts_and_legacy_ce(self):
        # Anonymized real HTTP 200 JSON responses captured from testgen v1.1 on gpu3.
        v11_cases = [
            (
                "AC",
                {
                    "mode": "ONLINE_JUDGE",
                    "contractVersion": "1.1",
                    "verdict": "AC",
                    "results": [
                        {
                            "id": "t1",
                            "verdict": "AC",
                            "stdout": "3\n",
                            "stderr": "",
                            "elapsedMs": 470,
                            "memoryKb": 5160,
                        }
                    ],
                },
                None,
            ),
            (
                "WA",
                {
                    "mode": "ONLINE_JUDGE",
                    "contractVersion": "1.1",
                    "verdict": "WA",
                    "results": [
                        {
                            "id": "t1",
                            "verdict": "WA",
                            "stdout": "99\n",
                            "stderr": "",
                            "elapsedMs": 468,
                            "memoryKb": 5284,
                        }
                    ],
                },
                None,
            ),
            (
                "CE",
                {
                    "mode": "ONLINE_JUDGE",
                    "contractVersion": "1.1",
                    "verdict": "CE",
                    "results": [
                        {
                            "id": "t1",
                            "verdict": "CE",
                            "stdout": "",
                            "stderr": "compilation failed",
                            "elapsedMs": 0,
                            "memoryKb": None,
                        }
                    ],
                    "compileError": "/src/main.cpp:2:13: error: 'x' was not declared\n",
                },
                "/src/main.cpp:2:13: error: 'x' was not declared\n",
            ),
            (
                "MLE",
                {
                    "mode": "ONLINE_JUDGE",
                    "contractVersion": "1.1",
                    "verdict": "MLE",
                    "results": [
                        {
                            "id": "t1",
                            "verdict": "MLE",
                            "stdout": "",
                            "stderr": "Killed\n",
                            "elapsedMs": 524,
                            "memoryKb": 65536,
                        }
                    ],
                },
                None,
            ),
            (
                "OLE",
                {
                    "mode": "ONLINE_JUDGE",
                    "contractVersion": "1.1",
                    "verdict": "OLE",
                    "results": [
                        {
                            "id": "t1",
                            "verdict": "OLE",
                            "stdout": "AAAA",
                            "stderr": "",
                            "elapsedMs": 747,
                            "memoryKb": 5720,
                        }
                    ],
                },
                None,
            ),
        ]
        for expected_verdict, payload, expected_ce in v11_cases:
            with self.subTest(verdict=expected_verdict):
                self.open.return_value = io.BytesIO(json.dumps(payload).encode())
                judged = self.client.evaluate(
                    "int main(){}", "cpp17", [JudgeTest("t1", "1 2\n", "3\n")], 1000, 64
                )
                self.assertEqual(judged.verdict, expected_verdict)
                self.assertEqual(judged.compile_error, expected_ce)
                self.assertEqual(set(judged.counts.keys()), set(VERDICTS))
                self.assertEqual(judged.counts[expected_verdict], 1)

        # Legacy CE format: compileError + empty results [] -> CE without JudgeError.
        legacy_ce = {
            "mode": "ONLINE_JUDGE",
            "compileError": "error: expected ';' before '}' token\n",
            "results": [],
        }
        self.open.return_value = io.BytesIO(json.dumps(legacy_ce).encode())
        judged_legacy = self.client.evaluate(
            "int main(){}",
            "cpp17",
            [JudgeTest("t1", "1\n", "1\n"), JudgeTest("t2", "2\n", "2\n")],
            1000,
            256,
        )
        self.assertEqual(judged_legacy.verdict, "CE")
        self.assertEqual(
            judged_legacy.compile_error, "error: expected ';' before '}' token\n"
        )
        self.assertEqual(judged_legacy.counts["CE"], 2)
        self.assertEqual([r.verdict for r in judged_legacy.results], ["CE", "CE"])

    def test_503_judge_busy_waits_by_retry_after_and_respects_max_wait(self):
        busy_client = HTTPJudgeClient(
            "http://judge.test", "fake-key", busy_max_wait_seconds=5.0
        )

        def busy_err(retry_after: str = "2") -> urllib.error.HTTPError:
            return urllib.error.HTTPError(
                "http://judge.test",
                503,
                "Service Unavailable",
                {"Retry-After": retry_after},
                io.BytesIO(b'{"detail":"judge is busy; retry later"}'),
            )

        # Wait 2s + 2s <= 5s and succeed on 3rd call (does not consume 5xx max_attempts).
        self.open.side_effect = [
            busy_err("2"),
            busy_err("2"),
            urllib.error.HTTPError(
                "http://judge.test", 502, "Bad Gateway", {}, io.BytesIO(b"")
            ),
            response([result("1")]),
        ]
        judged = busy_client.evaluate(
            "pass", "python3", [JudgeTest("1", "", "")], 1000, 256
        )
        self.assertEqual(judged.verdict, "AC")
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [2.0, 2.0, 1])

        # Exceeding busy_max_wait_seconds raises JudgeError cleanly.
        self.sleep.reset_mock()
        self.open.reset_mock()
        self.open.side_effect = [busy_err("2"), busy_err("2"), busy_err("2")]
        with self.assertRaisesRegex(JudgeError, "busy"):
            busy_client.evaluate("pass", "python3", [JudgeTest("1", "", "")], 1000, 256)
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [2.0, 2.0])

    def test_v11_test_and_request_byte_limits_are_configurable(self):
        self.assertEqual(DEFAULT_MAX_TEST_BYTES, 16 * 1024 * 1024)
        self.assertEqual(DEFAULT_MAX_REQUEST_BYTES, 64 * 1024 * 1024)
        self.assertEqual(DEFAULT_BUSY_MAX_WAIT_SECONDS, 300.0)

        # > 1,000,000 chars now passes default 16 MiB limit cleanly.
        self.open.return_value = response([result("1")])
        judged = self.client.evaluate(
            "pass",
            "python3",
            [JudgeTest("1", "x" * 2_000_000, "1\n")],
            1000,
            256,
        )
        self.assertEqual(judged.verdict, "AC")
        self.open.assert_called_once()

        # Configurable per-test and per-request limits from env.
        with patch.dict(
            "os.environ",
            {
                "JUDGE_URL": "http://judge.test",
                "JUDGE_API_KEY": "fake-key",
                "JUDGE_MAX_TEST_BYTES": "10",
                "JUDGE_MAX_REQUEST_BYTES": "500",
                "JUDGE_BUSY_MAX_WAIT_SECONDS": "12",
            },
            clear=True,
        ):
            env_client = HTTPJudgeClient.from_env()
        self.assertEqual(env_client.max_test_bytes, 10)
        self.assertEqual(env_client.max_request_bytes, 500)
        self.assertEqual(env_client.busy_max_wait_seconds, 12.0)

        self.open.reset_mock()
        with self.assertRaisesRegex(ValueError, "max_test_bytes"):
            env_client.evaluate(
                "pass", "python3", [JudgeTest("1", "123456", "12345")], 1000, 256
            )
        self.open.assert_not_called()

        small_req_client = HTTPJudgeClient(
            "http://judge.test",
            "fake-key",
            max_test_bytes=1000,
            max_request_bytes=120,
        )
        with self.assertRaisesRegex(ValueError, "max_request_bytes"):
            small_req_client.evaluate(
                "pass", "python3", [JudgeTest("1", "a" * 50, "b" * 50)], 1000, 256
            )
        self.open.assert_not_called()


class ResolveJudgeModeTests(unittest.TestCase):
    def test_auto_with_nonempty_env_returns_real(self):
        env = {"JUDGE_URL": "http://judge.test", "JUDGE_API_KEY": "fake-key"}
        self.assertEqual(resolve_judge_mode("auto", env), "real")

    def test_auto_missing_or_blank_env_raises_with_variable_names_only(self):
        cases = [
            ({}, ("JUDGE_URL", "JUDGE_API_KEY"), ()),
            (
                {"JUDGE_API_KEY": "secret-api-key"},
                ("JUDGE_URL",),
                ("JUDGE_API_KEY", "secret-api-key"),
            ),
            (
                {"JUDGE_URL": "http://secret-judge.test"},
                ("JUDGE_API_KEY",),
                ("JUDGE_URL", "http://secret-judge.test"),
            ),
            (
                {"JUDGE_URL": "", "JUDGE_API_KEY": "secret-api-key"},
                ("JUDGE_URL",),
                ("JUDGE_API_KEY", "secret-api-key"),
            ),
            (
                {"JUDGE_URL": "http://secret-judge.test", "JUDGE_API_KEY": "  \t\n"},
                ("JUDGE_API_KEY",),
                ("JUDGE_URL", "http://secret-judge.test"),
            ),
            (
                {"JUDGE_URL": "", "JUDGE_API_KEY": "   "},
                ("JUDGE_URL", "JUDGE_API_KEY"),
                (),
            ),
        ]
        for env, expected_names, forbidden_tokens in cases:
            with self.subTest(env_keys=sorted(env)):
                with self.assertRaises(JudgeConfigError) as caught:
                    resolve_judge_mode("auto", env)
                message = str(caught.exception)
                for name in expected_names:
                    self.assertIn(name, message)
                for token in forbidden_tokens:
                    self.assertNotIn(token, message)

    def test_mock_returns_mock_regardless_of_env(self):
        for env in (
            {},
            {"JUDGE_URL": "http://judge.test", "JUDGE_API_KEY": "fake-key"},
            {"JUDGE_URL": "", "JUDGE_API_KEY": ""},
        ):
            with self.subTest(env=env):
                self.assertEqual(resolve_judge_mode("mock", env), "mock")

    def test_real_returns_real_regardless_of_env(self):
        for env in (
            {},
            {"JUDGE_URL": "http://judge.test", "JUDGE_API_KEY": "fake-key"},
        ):
            with self.subTest(env=env):
                self.assertEqual(resolve_judge_mode("real", env), "real")

    def test_unknown_mode_raises_judge_config_error(self):
        with self.assertRaises(JudgeConfigError):
            resolve_judge_mode("invalid", {})

    def test_resolve_judge_host_requires_nonblank_value(self):
        self.assertEqual(resolve_judge_host({"JUDGE_HOST": " a6000 "}), "a6000")
        for env in ({}, {"JUDGE_HOST": ""}, {"JUDGE_HOST": "   \t"}):
            with self.subTest(env=env):
                with self.assertRaisesRegex(JudgeConfigError, "JUDGE_HOST"):
                    resolve_judge_host(env)

    def test_http_client_extracts_and_validates_contract_version(self):
        client = HTTPJudgeClient("http://judge.test", "fake-key")
        v11_body = json.dumps(
            {
                "mode": "ONLINE_JUDGE",
                "contractVersion": "1.1",
                "verdict": "AC",
                "results": [result("1", "AC")],
            }
        ).encode("utf-8")
        sample_test = JudgeTest("1", "1\n", "1\n")
        with patch(
            "codegen.judge.http_client.urllib.request.urlopen",
            return_value=io.BytesIO(v11_body),
        ):
            evaluated = client.evaluate(
                "int main(){}", "cpp17", [sample_test], 1000, 256
            )
        self.assertEqual(evaluated.contract_version, "1.1")
        self.assertEqual(client.last_contract_version, "1.1")
        self.assertNotIn("contract_version", evaluated.to_dict())

        # Legacy response without contractVersion leaves contract_version=None.
        legacy_client = HTTPJudgeClient("http://judge.test", "fake-key")
        with patch(
            "codegen.judge.http_client.urllib.request.urlopen",
            return_value=response([result("1", "AC")]),
        ):
            legacy = legacy_client.evaluate(
                "int main(){}", "cpp17", [sample_test], 1000, 256
            )
        self.assertIsNone(legacy.contract_version)
        self.assertIsNone(legacy_client.last_contract_version)

        # Malformed contractVersion raises JudgeError.
        for bad_version in ("", "   ", 11):
            with self.subTest(bad_version=bad_version):
                bad_body = json.dumps(
                    {
                        "mode": "ONLINE_JUDGE",
                        "contractVersion": bad_version,
                        "results": [result("1", "AC")],
                    }
                ).encode("utf-8")
                with patch(
                    "codegen.judge.http_client.urllib.request.urlopen",
                    return_value=io.BytesIO(bad_body),
                ):
                    with self.assertRaises(JudgeError):
                        client.evaluate(
                            "int main(){}", "cpp17", [sample_test], 1000, 256
                        )


if __name__ == "__main__":
    unittest.main()
