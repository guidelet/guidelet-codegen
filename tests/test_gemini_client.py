import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from codegen.llm.client import LLMClient, LLMFinishError, LLMTransportError
from codegen.llm.telemetry import summarize_raw
from config.settings import LLMSettings, Settings, SettingsError


class Response(io.BytesIO):
    status = 200


def response(parts=None, finish="STOP"):
    return Response(
        json.dumps(
            {
                "candidates": [
                    {
                        "content": {"parts": parts or [{"text": "2"}]},
                        "finishReason": finish,
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 4,
                    "candidatesTokenCount": 7,
                    "thoughtsTokenCount": 27,
                    "totalTokenCount": 38,
                },
            }
        ).encode()
    )


def failure(status, message="temporary error"):
    return urllib.error.HTTPError(
        "https://example.test",
        status,
        "error",
        {},
        io.BytesIO(json.dumps({"error": {"message": message}}).encode()),
    )


class GeminiTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        opener = patch("codegen.llm.client.urllib.request.urlopen")
        self.open = opener.start()
        self.addCleanup(opener.stop)
        sleeper = patch("codegen.llm.client.time.sleep")
        self.sleep = sleeper.start()
        self.addCleanup(sleeper.stop)

    def client(self, **options):
        return LLMClient(
            "https://generativelanguage.googleapis.com",
            "gemma-4-31b-it",
            api_style="gemini",
            api_key="fake-google-key",
            raw_output_dir=self.directory,
            **options,
        )

    def test_url_headers_system_and_generation_config(self):
        self.open.return_value = response()
        self.client(max_output_tokens=2048).chat("1+1=?", "System", 0.2, 42)
        request = self.open.call_args.args[0]
        self.assertEqual(
            request.full_url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemma-4-31b-it:generateContent",
        )
        self.assertEqual(request.get_header("X-goog-api-key"), "fake-google-key")
        self.assertIsNone(request.get_header("Authorization"))
        body = json.loads(request.data)
        self.assertEqual(body["systemInstruction"], {"parts": [{"text": "System"}]})
        self.assertEqual(body["contents"][0]["parts"][0]["text"], "1+1=?")
        self.assertEqual(
            body["generationConfig"],
            {"temperature": 0.2, "seed": 42, "maxOutputTokens": 2048},
        )
        for path in self.directory.iterdir():
            self.assertNotIn(b"fake-google-key", path.read_bytes())

    def test_thought_answer_multi_part_json_and_raw_metadata(self):
        parts = [
            {"text": "NOT JSON", "thought": True},
            {"text": '{"answer":'},
            {"text": "more reasoning", "thought": True},
            {"text": "7}", "thought": False},
        ]
        self.open.return_value = response(parts)
        client = self.client()
        client.current_step = "P5"
        result = client.chat_json(
            "prompt", schema={"type": "object", "required": ["answer"]}
        )
        self.assertEqual(result, {"answer": 7})
        saved = json.loads(next(self.directory.glob("*.parsed.json")).read_text())
        self.assertEqual(saved["answer_text"], '{"answer":7}')
        self.assertEqual(saved["thought_text"], "NOT JSONmore reasoning")
        self.assertEqual(saved["finishReason"], "STOP")
        self.assertEqual(saved["usageMetadata"]["totalTokenCount"], 38)
        usage = summarize_raw(self.directory)
        self.assertEqual(usage["by_step"]["P5"]["input_tokens"], 4)
        self.assertEqual(usage["totals"]["output_tokens"], 34)
        self.assertEqual(usage["totals"]["total_tokens"], 38)

    def test_abnormal_finish_is_not_retried_as_json_error(self):
        for reason in ("MAX_TOKENS", "SAFETY", None):
            with self.subTest(reason=reason):
                self.open.reset_mock()
                self.open.return_value = response([{"text": "partial"}], finish=reason)
                with self.assertRaisesRegex(LLMFinishError, "finishReason"):
                    self.client().chat_json("prompt", schema={})
                self.assertEqual(self.open.call_count, 1)

    def test_thought_only_is_not_used_as_answer(self):
        self.open.return_value = response([{"text": "reasoning", "thought": True}])
        with self.assertRaisesRegex(LLMFinishError, "no answer_text"):
            self.client().chat("prompt")

    def test_503_then_success_and_counter(self):
        self.open.side_effect = [failure(503), response()]
        client = self.client()
        client.current_step = "P2"
        self.assertEqual(client.chat("prompt"), "2")
        self.sleep.assert_called_once_with(15)
        self.assertEqual(
            summarize_raw(self.directory)["by_step"]["P2"]["status_503"], 1
        )

    def test_full_backoff_schedule_bounded_to_five_retries(self):
        self.open.side_effect = [
            failure(status) for status in (429, 503, 429, 503, 429, 503)
        ]
        with self.assertRaises(LLMTransportError):
            self.client().chat("prompt")
        self.assertEqual(self.open.call_count, 6)
        self.assertEqual(
            sum(call.args[0] for call in self.sleep.call_args_list),
            15 + 30 + 60 + 120 + 240,
        )
        self.assertTrue(all(call.args[0] <= 60 for call in self.sleep.call_args_list))
        metadata = sorted(
            [json.loads(p.read_text()) for p in self.directory.glob("*.meta.json")],
            key=lambda row: row["attempt"],
        )
        self.assertEqual(
            [row.get("retry_delay_seconds", 0) for row in metadata],
            [15, 30, 60, 120, 240, 0],
        )

    def test_400_401_403_not_retried(self):
        for status in (400, 401, 403):
            with self.subTest(status=status):
                self.open.reset_mock()
                self.open.side_effect = failure(status)
                with self.assertRaises(LLMTransportError):
                    self.client().chat("prompt", "system")
                self.assertEqual(self.open.call_count, 1)
        self.sleep.assert_not_called()

    def test_specific_system_rejection_falls_back_once(self):
        self.open.side_effect = [
            failure(400, "systemInstruction not supported"),
            response(),
        ]
        self.assertEqual(self.client().chat("prompt", "system"), "2")
        body = json.loads(self.open.call_args.args[0].data)
        self.assertNotIn("systemInstruction", body)
        self.assertEqual(body["contents"][0]["parts"][0]["text"], "system\n\nprompt")
        self.sleep.assert_not_called()

    def test_optional_thinking_config(self):
        self.open.return_value = response()
        self.client(thinking_level="high").chat("prompt")
        body = json.loads(self.open.call_args.args[0].data)
        self.assertEqual(
            body["generationConfig"]["thinkingConfig"], {"thinkingLevel": "high"}
        )

    def test_new_environment_precedence_and_secret_repr(self):
        env = {
            "LLM_URL": "https://example.test",
            "LLM_MODEL": "gemma-4-31b-it",
            "LLM_API_STYLE": "gemini",
            "GOOGLE_API_KEY": "private-google-test-key",
            "OLLAMA_URL": "http://legacy.test",
            "OLLAMA_MODEL": "old",
            "JUDGE_URL": "http://judge.test",
            "JUDGE_API_KEY": "private-judge-test-key",
            "OPENR1_ROOT": "data/raw/open-r1/2026-10-15",
        }
        settings = Settings.from_env(env)
        self.assertEqual(settings.llm_model, "gemma-4-31b-it")
        self.assertEqual(settings.ollama_model, "old")
        self.assertNotIn(env["GOOGLE_API_KEY"], repr(settings))
        self.assertNotIn(env["JUDGE_API_KEY"], repr(settings))
        with patch.dict(os.environ, env, clear=True):
            client = LLMClient.from_env(raw_output_dir=self.directory)
        self.assertEqual(client.api_style, "gemini")
        self.assertEqual(client.model, "gemma-4-31b-it")
        self.assertEqual(client.api_key, env["GOOGLE_API_KEY"])
        with self.assertRaisesRegex(SettingsError, "GOOGLE_API_KEY"):
            LLMSettings.from_env({**env, "GOOGLE_API_KEY": ""})


if __name__ == "__main__":
    unittest.main()
