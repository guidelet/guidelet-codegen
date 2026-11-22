import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from jsonschema import SchemaError

from codegen.llm.client import (
    LLMClient,
    LLMResponseError,
    LLMTransportError,
    chat,
    chat_json,
)

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "integer"}},
    "required": ["answer"],
    "additionalProperties": False,
}


class Response(io.BytesIO):
    status = 200


def response(content, style="ollama"):
    envelope = (
        {"message": {"content": content}}
        if style == "ollama"
        else {"choices": [{"message": {"content": content}}]}
    )
    return Response(json.dumps(envelope).encode("utf-8"))


def http_error(status, body=b"temporary failure", retry_after=None):
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    return urllib.error.HTTPError(
        "http://llm.test", status, "error", headers, io.BytesIO(body)
    )


class LLMClientTests(unittest.TestCase):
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
        return LLMClient("http://llm.test/", raw_output_dir=self.directory, **options)

    def payload(self, call=0):
        return json.loads(self.open.call_args_list[call].args[0].data)

    def test_ollama_chat_payload_timeout_and_raw_logs(self):
        self.open.return_value = response("hello")
        client = self.client(api_key="test-private-key", timeout_seconds=12)
        self.assertEqual(client.chat("prompt", "system", 0.25, 42), "hello")
        request = self.open.call_args.args[0]
        self.assertEqual(request.full_url, "http://llm.test/api/chat")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-private-key")
        self.assertEqual(self.open.call_args.kwargs["timeout"], 12)
        self.assertEqual(
            self.payload()["messages"],
            [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "prompt"},
            ],
        )
        self.assertEqual(self.payload()["options"], {"temperature": 0.25, "seed": 42})
        self.assertFalse(self.payload()["stream"])
        files = list(self.directory.iterdir())
        self.assertEqual(len(files), 3)
        for path in files:
            self.assertNotIn(b"test-private-key", path.read_bytes())
        raw_request = next(self.directory.glob("*.request.json")).read_bytes()
        self.assertEqual(raw_request, request.data)
        raw_response = next(self.directory.glob("*.response.txt")).read_bytes()
        self.assertEqual(json.loads(raw_response)["message"]["content"], "hello")

    def test_openai_chat_payload(self):
        self.open.return_value = response("hello", "openai")
        self.assertEqual(
            self.client(api_style="openai").chat("prompt", "", 0.4, 0), "hello"
        )
        self.assertEqual(
            self.open.call_args.args[0].full_url, "http://llm.test/v1/chat/completions"
        )
        self.assertEqual(self.payload()["temperature"], 0.4)
        self.assertEqual(self.payload()["seed"], 0)
        self.assertNotIn("options", self.payload())

    def test_json_schema_for_both_styles(self):
        for style in ("ollama", "openai"):
            with self.subTest(style=style):
                self.open.return_value = response('{"answer": 7}', style)
                result = self.client(api_style=style).chat_json("prompt", schema=SCHEMA)
                self.assertEqual(result, {"answer": 7})
                payload = json.loads(self.open.call_args.args[0].data)
                if style == "ollama":
                    self.assertEqual(payload["format"], SCHEMA)
                else:
                    self.assertEqual(
                        payload["response_format"]["json_schema"]["schema"], SCHEMA
                    )

    def test_parse_and_schema_failure_retry_then_succeed(self):
        self.open.side_effect = [
            response("not JSON"),
            response('{"answer": "wrong type"}'),
            response('{"answer": 7}'),
        ]
        self.assertEqual(
            self.client().chat_json("prompt", schema=SCHEMA), {"answer": 7}
        )
        self.assertEqual(self.open.call_count, 3)
        self.assertIn("Correction attempt 1", self.payload(1)["messages"][0]["content"])

    def test_json_attempts_are_bounded(self):
        self.open.side_effect = lambda *args, **kwargs: response("bad JSON")
        with self.assertRaisesRegex(LLMResponseError, "after 3 attempts"):
            self.client().chat_json("prompt", schema=SCHEMA)
        self.assertEqual(self.open.call_count, 3)

    def test_non_object_and_non_json_number_rejected(self):
        for content in ("[]", '{"answer": NaN}'):
            with self.subTest(content=content):
                self.open.return_value = response(content)
                with self.assertRaises(LLMResponseError):
                    self.client(json_attempts=1).chat_json("prompt", schema={})

    def test_invalid_schema_fails_before_request(self):
        with self.assertRaises(SchemaError):
            self.client().chat_json("prompt", schema={"type": "not-a-type"})
        self.open.assert_not_called()

    def test_backoff_for_429_and_5xx(self):
        self.open.side_effect = [
            http_error(429, retry_after="3"),
            http_error(503),
            response("ok"),
        ]
        self.assertEqual(self.client().chat("prompt"), "ok")
        self.assertEqual([call.args[0] for call in self.sleep.call_args_list], [3, 2])
        self.assertEqual(len(list(self.directory.glob("*.response.txt"))), 3)
        bodies = [path.read_bytes() for path in self.directory.glob("*.response.txt")]
        self.assertEqual(bodies.count(b"temporary failure"), 2)

    def test_network_errors_retry_and_timeout_is_forwarded(self):
        self.open.side_effect = [
            urllib.error.URLError("offline"),
            TimeoutError(),
            response("ok"),
        ]
        self.assertEqual(self.client(timeout_seconds=9).chat("prompt"), "ok")
        self.assertEqual(
            [call.kwargs["timeout"] for call in self.open.call_args_list], [9, 9, 9]
        )
        self.assertEqual([call.args[0] for call in self.sleep.call_args_list], [1, 2])

    def test_permanent_http_error_is_not_retried(self):
        self.open.side_effect = http_error(401)
        with self.assertRaisesRegex(LLMTransportError, "401"):
            self.client().chat("prompt")
        self.assertEqual(self.open.call_count, 1)
        self.sleep.assert_not_called()

    def test_transport_retry_limit_and_backoff_cap(self):
        self.open.side_effect = [http_error(503, retry_after="1000") for _ in range(3)]
        with self.assertRaises(LLMTransportError):
            self.client(max_backoff_seconds=4).chat("prompt")
        self.assertEqual(self.open.call_count, 3)
        self.assertEqual([call.args[0] for call in self.sleep.call_args_list], [4, 4])

    def test_invalid_envelope(self):
        self.open.return_value = Response(b'{"choices": []}')
        with self.assertRaises(LLMResponseError):
            self.client(api_style="openai").chat("prompt")

    def test_optional_seed_omitted(self):
        self.open.return_value = response("ok")
        self.client().chat("prompt")
        self.assertNotIn("seed", self.payload()["options"])

    def test_configuration_validation(self):
        for options in (
            {"api_style": "other"},
            {"timeout_seconds": 0},
            {"timeout_seconds": float("nan")},
            {"json_attempts": 4},
            {"transport_attempts": 0},
            {"backoff_seconds": -1},
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    self.client(**options)

    def test_env_and_module_entrypoints(self):
        with patch.dict("os.environ", {"OLLAMA_URL": "http://llm.test"}, clear=True):
            client = LLMClient.from_env(raw_output_dir=self.directory)
        self.assertEqual(client.model, "gemma4:31b-cloud")
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "OLLAMA_URL"):
                LLMClient.from_env()
        with patch("codegen.llm.client.LLMClient.from_env", return_value=client):
            self.open.side_effect = [response("ok"), response('{"answer": 1}')]
            self.assertEqual(chat("prompt", "system", 0, 1), "ok")
            self.assertEqual(chat_json("prompt", schema=SCHEMA), {"answer": 1})

    def test_json_mode_off_and_schema_validation_and_array_schema_payload(self):
        from config.settings import SettingsError, resolve_llm_json_mode

        # Default and explicit off work on every api_style and keep chat() payload free of response_format.
        self.assertEqual(resolve_llm_json_mode({}, api_style="gemini"), "off")
        self.assertEqual(
            resolve_llm_json_mode({"LLM_JSON_MODE": "off"}, api_style="openai"), "off"
        )
        self.open.return_value = response("plain text", "openai")
        self.assertEqual(
            self.client(api_style="openai", json_mode="off").chat(
                "prompt", "sys", 0.2, 42
            ),
            "plain text",
        )
        self.assertNotIn("response_format", self.payload())

        # schema is rejected cleanly for non-openai styles (no fallback) and unknown modes fail.
        for bad_env, style in (
            ({"LLM_JSON_MODE": "schema"}, "gemini"),
            ({"LLM_JSON_MODE": "schema"}, "ollama"),
            ({"LLM_JSON_MODE": "json_object"}, "openai"),
        ):
            with self.subTest(bad_env=bad_env, style=style):
                with self.assertRaises(SettingsError):
                    resolve_llm_json_mode(bad_env, api_style=style)
        with self.assertRaises(SettingsError):
            self.client(api_style="gemini", api_key="k", json_mode="schema")
        with self.assertRaises(SettingsError):
            self.client(api_style="ollama", json_mode="schema")

        # schema mode with openai array schema sends exact response_format and performs 1 attempt (no silent retry/repair).
        array_schema = {
            "type": "array",
            "minItems": 1,
            "maxItems": 1,
            "items": {
                "type": "object",
                "required": ["name"],
                "additionalProperties": False,
                "properties": {"name": {"type": "string"}},
            },
        }
        self.open.reset_mock()
        self.open.return_value = response('[{"name": "Greedy"}]', "openai")
        client = self.client(api_style="openai", json_mode="schema")
        result = client.chat_json(
            "prompt",
            "exact system",
            0.2,
            42,
            schema=array_schema,
            schema_name="approach",
            max_attempts=1,
        )
        self.assertEqual(result, [{"name": "Greedy"}])
        sent = self.payload()
        self.assertEqual(
            sent["response_format"],
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "approach",
                    "strict": True,
                    "schema": array_schema,
                },
            },
        )
        self.assertEqual(sent["messages"][0]["content"], "exact system")
        self.assertEqual(self.open.call_count, 1)

        # Malformed JSON in array schema mode fails immediately without silent retry or regex repair.
        self.open.reset_mock()
        self.open.return_value = response('[{"name": "bad\\escape"}]', "openai")
        with self.assertRaises(LLMResponseError):
            client.chat_json(
                "prompt",
                "exact system",
                0.2,
                42,
                schema=array_schema,
                schema_name="approach",
                max_attempts=1,
            )
        self.assertEqual(self.open.call_count, 1)

    def test_schema_strip_removes_unique_items_on_wire_but_validates_original_schema(
        self,
    ):
        from config.settings import (
            resolve_llm_json_schema_strip,
            strip_schema_keywords,
        )

        self.assertEqual(resolve_llm_json_schema_strip({}), ("uniqueItems",))
        self.assertEqual(
            resolve_llm_json_schema_strip({"LLM_JSON_SCHEMA_STRIP": ""}), ()
        )
        self.assertEqual(
            resolve_llm_json_schema_strip(
                {"LLM_JSON_SCHEMA_STRIP": "uniqueItems, minLength, uniqueItems"}
            ),
            ("uniqueItems", "minLength"),
        )

        nested_schema = {
            "type": "array",
            "minItems": 1,
            "maxItems": 1,
            "uniqueItems": True,
            "items": {
                "type": "object",
                "required": ["tags", "extra"],
                "additionalProperties": False,
                "properties": {
                    "tags": {
                        "type": "array",
                        "uniqueItems": True,
                        "items": {"type": "string"},
                    },
                    "extra": {
                        "anyOf": [
                            {
                                "type": "array",
                                "uniqueItems": True,
                                "items": {"type": "string"},
                            }
                        ]
                    },
                },
            },
        }
        client = self.client(
            api_style="openai",
            json_mode="schema",
            json_schema_strip=("uniqueItems",),
        )
        self.open.reset_mock()
        self.open.return_value = response(
            '[{"tags": ["a", "b"], "extra": ["x"]}]', "openai"
        )
        parsed = client.chat_json(
            "prompt",
            "sys",
            0.2,
            42,
            schema=nested_schema,
            schema_name="approach",
            max_attempts=1,
        )
        self.assertEqual(parsed, [{"tags": ["a", "b"], "extra": ["x"]}])
        wire = self.payload()["response_format"]["json_schema"]["schema"]
        self.assertNotIn('"uniqueItems"', json.dumps(wire))
        self.assertEqual(wire, strip_schema_keywords(nested_schema, ("uniqueItems",)))
        # Original schema is never mutated.
        self.assertTrue(nested_schema["uniqueItems"])
        self.assertTrue(nested_schema["items"]["properties"]["tags"]["uniqueItems"])

        # Duplicate array elements violate original schema's uniqueItems -> rejected locally with 1 attempt.
        self.open.reset_mock()
        self.open.return_value = response(
            '[{"tags": ["dup", "dup"], "extra": ["x"]}]', "openai"
        )
        with self.assertRaisesRegex(LLMResponseError, "non-unique"):
            client.chat_json(
                "prompt",
                "sys",
                0.2,
                42,
                schema=nested_schema,
                schema_name="approach",
                max_attempts=1,
            )
        self.assertEqual(self.open.call_count, 1)


if __name__ == "__main__":
    unittest.main()
