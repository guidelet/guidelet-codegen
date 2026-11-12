import io
import json
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from jsonschema import Draft202012Validator

from codegen.judge.http_client import (
    CaseResult,
    HTTPJudgeClient,
    JudgeConfigError,
    JudgeError,
    JudgeTest,
    MockJudgeClient,
    clamp_limits,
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
        self.assertEqual(judged.counts, {"AC": 1, "WA": 1, "RE": 0, "TLE": 0})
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
        self.assertEqual(sum(judged.counts.values()), 0)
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


if __name__ == "__main__":
    unittest.main()
