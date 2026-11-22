"""Standalone LLM client, thiết kế theo ollama.py@fd07178, không sao chép.

Supports Gemini, Ollama and OpenAI chat envelopes, configurable per-request timeouts,
bounded transport retries, and at most three JSON generation attempts.
Raw request/response bytes are saved per HTTP attempt; auth headers are omitted.
Gemini thought parts are stored separately and never passed to JSON/code parsers.
This implementation has no dependency on testgen, domain, runtime, or sandbox.
"""

from __future__ import annotations

import http.client
import json
import logging
import math
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NotRequired, TypedDict
from urllib.parse import quote

from jsonschema import ValidationError
from jsonschema.validators import validator_for

from codegen.llm.budget import Budget
from config.settings import (
    DEFAULT_LLM_JSON_MODE,
    DEFAULT_LLM_JSON_SCHEMA_STRIP,
    LLMSettings,
    resolve_llm_json_mode,
    strip_schema_keywords,
)

# Caller-supplied JSON Schemas and their validated objects have heterogeneous,
# schema-dependent values; Any is limited to values at this JSON boundary.
type JSONObject = dict[str, Any]
type JSONValue = JSONObject | list[Any]


class GeminiTextPart(TypedDict):
    text: str


class GeminiContent(TypedDict):
    role: str
    parts: list[GeminiTextPart]


class GeminiSystemInstruction(TypedDict):
    parts: list[GeminiTextPart]


class GeminiGenerationConfig(TypedDict):
    temperature: float
    maxOutputTokens: int
    seed: NotRequired[int]
    thinkingConfig: NotRequired[dict[str, str]]


class GeminiPayload(TypedDict):
    contents: list[GeminiContent]
    generationConfig: GeminiGenerationConfig
    systemInstruction: NotRequired[GeminiSystemInstruction]


LOG = logging.getLogger(__name__)


class LLMTransportError(RuntimeError):
    """The HTTP request failed after the configured transport attempts."""

    def __init__(self, message: str, *, status: int | None = None, detail: str = ""):
        super().__init__(message)
        self.status, self.detail = status, detail


class LLMResponseError(ValueError):
    """The response envelope, content, or generated JSON is invalid."""


class LLMFinishError(RuntimeError):
    """Generation did not finish normally; do not retry it as a JSON typo."""


class LLMClient:
    def __init__(
        self,
        url: str,
        model: str = "gemma4:31b-cloud",
        *,
        api_style: str = "ollama",
        api_key: str | None = None,
        timeout_seconds: float = 60,
        transport_attempts: int = 3,
        json_attempts: int = 3,
        backoff_seconds: float = 1,
        max_backoff_seconds: float = 30,
        raw_output_dir: str | Path = "runs/llm",
        max_output_tokens: int = 32768,
        thinking_level: str | None = None,
        gemini_retries: int = 5,
        reasoning_effort: str | None = None,
        budget: Budget | None = None,
        json_mode: str = DEFAULT_LLM_JSON_MODE,
        json_schema_strip: Sequence[str] = DEFAULT_LLM_JSON_SCHEMA_STRIP,
    ):
        if not url.strip() or not model.strip():
            raise ValueError("url and model must not be empty")
        if api_style not in {"ollama", "openai", "gemini"}:
            raise ValueError("api_style must be ollama, openai, or gemini")
        validated_json_mode = resolve_llm_json_mode(
            {"LLM_JSON_MODE": json_mode}, api_style=api_style
        )
        if api_key and any(
            ord(character) < 33 or ord(character) > 126 for character in api_key
        ):
            raise ValueError("API key must be printable ASCII without whitespace")
        if api_style == "gemini" and not api_key:
            raise ValueError("GOOGLE_API_KEY is required for Gemini")
        if type(max_output_tokens) is not int or max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        if thinking_level not in (None, "high", "minimal"):
            raise ValueError("Gemma thinking_level must be high, minimal, or None")
        if type(gemini_retries) is not int or not 0 <= gemini_retries <= 5:
            raise ValueError("gemini_retries must be between 0 and 5")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        if type(transport_attempts) is not int or not 1 <= transport_attempts <= 3:
            raise ValueError("transport_attempts must be between 1 and 3")
        if type(json_attempts) is not int or not 1 <= json_attempts <= 3:
            raise ValueError("json_attempts must be between 1 and 3")
        if any(
            not math.isfinite(value) or value < 0
            for value in (backoff_seconds, max_backoff_seconds)
        ):
            raise ValueError("backoff values must be finite and nonnegative")
        if reasoning_effort not in (None, "low", "medium", "high"):
            raise ValueError("reasoning_effort must be low, medium, high, or None")
        if reasoning_effort and api_style != "openai":
            raise ValueError("reasoning_effort requires openai API style")
        self.reasoning_effort = reasoning_effort
        self.budget = budget
        self.json_mode = validated_json_mode
        self.json_schema_strip: tuple[str, ...] = tuple(
            dict.fromkeys(part.strip() for part in json_schema_strip if part.strip())
        )
        self.url = url.rstrip("/")
        self.model = model
        self.api_style = api_style
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.transport_attempts = transport_attempts
        self.json_attempts = json_attempts
        self.backoff_seconds = backoff_seconds
        self.max_backoff_seconds = max_backoff_seconds
        self.raw_output_dir = Path(raw_output_dir)
        self.max_output_tokens = max_output_tokens
        self.thinking_level = thinking_level
        self.gemini_retries = gemini_retries
        self.current_step = "unassigned"
        self._last_raw_stem: Path | None = None
        self._gemini_system_supported = True

    @classmethod
    # Forward heterogeneous constructor overrides; the constructor validates them.
    def from_env(cls, **options: Any) -> LLMClient:
        """Load only LLM settings; judge/dataset settings are not required."""
        settings = LLMSettings.from_env()
        if settings.api_style == "gemini":
            options.setdefault("api_key", settings.google_api_key)
        elif settings.api_style == "openai":
            options.setdefault("api_key", settings.api_key)
        options.setdefault(
            "reasoning_effort",
            os.environ.get("LLM_REASONING_EFFORT", "").strip() or None,
        )
        if os.environ.get("LLM_PROVIDER", "").strip() == "groq":
            budget_path = os.environ.get("LLM_BUDGET_PATH", "").strip()
            if not budget_path or not Path(budget_path).is_absolute():
                raise ValueError(
                    "Groq requires absolute shared LLM_BUDGET_PATH (reuse across runs and processes)"
                )
            options.setdefault(
                "budget",
                Budget(
                    Path(budget_path),
                    scope="groq:" + settings.url,
                    max_wait=float(os.environ.get("LLM_QUOTA_MAX_WAIT_SECONDS", "60")),
                ),
            )
        options.setdefault(
            "max_output_tokens", int(os.environ.get("LLM_MAX_OUTPUT_TOKENS", "32768"))
        )
        options.setdefault(
            "timeout_seconds",
            float(
                os.environ.get(
                    "LLM_TIMEOUT_SECONDS",
                    "600" if settings.api_style == "gemini" else "60",
                )
            ),
        )
        options.setdefault(
            "thinking_level", os.environ.get("LLM_THINKING_LEVEL", "").strip() or None
        )
        options.setdefault("json_mode", settings.json_mode)
        options.setdefault("json_schema_strip", settings.json_schema_strip)
        return cls(
            settings.url, settings.model, api_style=settings.api_style, **options
        )

    def chat(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0,
        seed: int | None = None,
    ) -> str:
        return self._chat(prompt, system, temperature, seed)

    def chat_json(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0,
        seed: int | None = None,
        *,
        schema: JSONObject,
        schema_name: str = "response",
        max_attempts: int | None = None,
    ) -> JSONValue:
        validator_class = validator_for(schema)
        validator_class.check_schema(schema)
        validator = validator_class(schema)
        attempts = self.json_attempts if max_attempts is None else max_attempts
        if type(attempts) is not int or not 1 <= attempts <= 3:
            raise ValueError("max_attempts must be between 1 and 3")
        expects_array = schema.get("type") == "array"
        if expects_array:
            raw = self._chat(
                prompt,
                system,
                temperature,
                seed,
                schema=schema,
                schema_name=schema_name,
            )
            try:
                result: JSONValue = json.loads(
                    raw,
                    parse_constant=self._invalid_constant,
                )
                if not isinstance(result, list):
                    raise LLMResponseError("JSON response must be an array")
                validator.validate(result)
                return result
            except (json.JSONDecodeError, ValidationError, LLMResponseError) as error:
                raise LLMResponseError(
                    f"Invalid JSON array response: {error}"
                ) from error

        instruction = "Return one JSON object matching the supplied JSON Schema."
        for attempt in range(attempts):
            try:
                raw = self._chat(
                    prompt,
                    f"{system}\n{instruction}".strip(),
                    temperature,
                    seed,
                    schema=schema,
                    schema_name=schema_name,
                )
                fence = re.fullmatch(
                    r"\s*```(?:json)?\s*\n?(.*?)\s*```\s*",
                    raw,
                    re.DOTALL | re.IGNORECASE,
                )
                obj_result = json.loads(
                    fence.group(1) if fence else raw,
                    parse_constant=self._invalid_constant,
                )
                if not isinstance(obj_result, dict):
                    raise LLMResponseError("JSON response must be an object")
                validator.validate(obj_result)
                return obj_result
            except (json.JSONDecodeError, ValidationError, LLMResponseError) as error:
                if attempt + 1 == attempts:
                    raise LLMResponseError(
                        f"Invalid JSON response after {attempts} attempts"
                    ) from error
                instruction = (
                    "The previous response failed JSON parsing or schema validation. "
                    "Regenerate one complete JSON object matching the supplied schema. "
                    f"Correction attempt {attempt + 1}."
                )
        raise AssertionError("unreachable")

    @staticmethod
    def _invalid_constant(value: str) -> None:
        raise LLMResponseError(f"Non-JSON numeric constant: {value}")

    def _chat(
        self,
        prompt: str,
        system: str,
        temperature: float,
        seed: int | None,
        *,
        schema: JSONObject | None = None,
        schema_name: str = "response",
    ) -> str:
        if self.api_style == "gemini":
            return self._gemini_chat(prompt, system, temperature, seed, schema=schema)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        # Provider-specific request envelopes contain heterogeneous nested JSON values.
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if self.api_style == "ollama":
            endpoint = "/api/chat"
            payload["options"] = {"temperature": temperature}
            if seed is not None:
                payload["options"]["seed"] = seed
            if schema is not None:
                payload["format"] = schema
        else:
            endpoint = "/v1/chat/completions"
            payload["max_completion_tokens"] = self.max_output_tokens
            if self.reasoning_effort:
                payload["reasoning_effort"] = self.reasoning_effort
            payload["temperature"] = temperature
            if seed is not None:
                payload["seed"] = seed
            if schema is not None:
                wire_schema = (
                    strip_schema_keywords(schema, self.json_schema_strip)
                    if self.json_mode == "schema" and self.json_schema_strip
                    else schema
                )
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": wire_schema,
                    },
                }
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        base = self.url.removesuffix("/v1") if self.api_style == "openai" else self.url
        raw = self._post(base + endpoint, body)
        try:
            envelope = json.loads(raw)
            content = (
                envelope["message"]["content"]
                if self.api_style == "ollama"
                else envelope["choices"][0]["message"]["content"]
            )
            if self.api_style == "openai":
                finish = envelope["choices"][0].get("finish_reason")
                if finish not in (None, "stop"):
                    raise LLMFinishError("OpenAI generation did not finish normally")
            if not isinstance(content, str):
                raise TypeError("message content is not a string")
            return content
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise LLMResponseError("Invalid LLM response envelope") from error

    def _gemini_chat(
        self,
        prompt: str,
        system: str,
        temperature: float,
        seed: int | None,
        *,
        schema: JSONObject | None = None,
    ) -> str:
        config: GeminiGenerationConfig = {
            "temperature": temperature,
            "maxOutputTokens": self.max_output_tokens,
        }
        if seed is not None:
            config["seed"] = seed
        if self.thinking_level is not None:
            config["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        if schema is not None:
            # Gemma structured-output API support is not assumed: send schema as text.
            prompt += "\nJSON Schema:\n" + json.dumps(schema, ensure_ascii=False)
        payload: GeminiPayload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": config,
        }
        if system and self._gemini_system_supported:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        elif system:
            payload["contents"][0]["parts"][0]["text"] = system + "\n\n" + prompt
        model = quote(self.model.removeprefix("models/"), safe="-_.")
        url = self.url + f"/v1beta/models/{model}:generateContent"
        try:
            raw = self._post(
                url,
                json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(
                    "utf-8"
                ),
            )
        except LLMTransportError as error:
            # Only a specifically rejected systemInstruction triggers one compatibility
            # fallback; unrelated 400s are never retried. Gemma normally supports it.
            detail = error.detail.casefold().replace("_", "").replace(" ", "")
            if (
                error.status != 400
                or "systemInstruction" not in payload
                or "systeminstruction" not in detail
            ):
                raise
            self._gemini_system_supported = False
            del payload["systemInstruction"]
            payload["contents"][0]["parts"][0]["text"] = system + "\n\n" + prompt
            raw = self._post(
                url,
                json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(
                    "utf-8"
                ),
            )
        try:
            envelope = json.loads(raw)
            candidate = (envelope.get("candidates") or [{}])[0]
            parts = candidate.get("content", {}).get("parts", [])
            # Live probe and Google's Part schema confirm thought:true marks reasoning.
            answer = "".join(
                part["text"]
                for part in parts
                if isinstance(part.get("text"), str) and part.get("thought") is not True
            )
            thought = "".join(
                part["text"]
                for part in parts
                if isinstance(part.get("text"), str) and part.get("thought") is True
            )
            finish = candidate.get("finishReason")
            parsed = {
                "answer_text": answer,
                "thought_text": thought,
                "usageMetadata": envelope.get("usageMetadata", {}),
                "finishReason": finish,
                "system_instruction_fallback": not self._gemini_system_supported,
                "thinkingConfig": config.get("thinkingConfig"),
            }
            if self._last_raw_stem is not None:
                self._last_raw_stem.with_suffix(".parsed.json").write_text(
                    json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            if finish != "STOP":
                blocked = envelope.get("promptFeedback", {}).get("blockReason")
                raise LLMFinishError(
                    f"Gemini finishReason={finish or 'MISSING'}"
                    + (f"; blockReason={blocked}" if blocked else "")
                )
            if not answer.strip():
                raise LLMFinishError(
                    "Gemini returned STOP but no answer_text (thought-only response)"
                )
            return answer
        except (ValueError, TypeError, AttributeError, KeyError, IndexError) as error:
            raise LLMResponseError("Invalid Gemini response envelope") from error

    def _post(self, url: str, body: bytes) -> bytes:
        if self.budget is None:
            return self._post_attempts(url, body)
        with self.budget.locked():
            return self._post_attempts(url, body)

    def _redact(self, value: bytes) -> bytes:
        if self.api_key:
            value = value.replace(self.api_key.encode(), b"[REDACTED]")
            value = value.replace(
                json.dumps(self.api_key)[1:-1].encode(), b"[REDACTED]"
            )
        return value

    def _post_attempts(self, url: str, body: bytes) -> bytes:
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "guidelet-codegen/0.1 (baseline M1)",
        }
        if self.api_key:
            headers[
                "x-goog-api-key" if self.api_style == "gemini" else "Authorization"
            ] = self.api_key if self.api_style == "gemini" else f"Bearer {self.api_key}"
        self.raw_output_dir.mkdir(parents=True, exist_ok=True)
        attempts = (
            self.gemini_retries + 1
            if self.api_style == "gemini"
            else self.transport_attempts
        )
        for attempt in range(attempts):
            reservation = (
                self.budget.reserve(body, self.max_output_tokens)
                if self.budget
                else None
            )
            stem = self.raw_output_dir / uuid.uuid4().hex
            self._last_raw_stem = stem
            stem.with_suffix(".request.json").write_bytes(self._redact(body))
            response_body: bytes = b""
            # Raw attempt metadata mixes status, headers, timings and optional error fields.
            metadata: dict[str, Any] = {
                "url": self._redact(url.encode()).decode(),
                "method": "POST",
                "api_style": self.api_style,
                "attempt": attempt + 1,
                "headers": {"Content-Type": "application/json"},
                "step": self.current_step,
            }
            started = time.monotonic()
            error: Exception | None = None
            retry_after: str | None = None
            delay = 0.0
            try:
                request = urllib.request.Request(
                    url, data=body, headers=headers, method="POST"
                )
                with urllib.request.urlopen(
                    request, timeout=self.timeout_seconds
                ) as response:
                    metadata["status"] = response.status
                    response_body = response.read()
                    if self.budget and reservation is not None:
                        self.budget.reconcile(
                            reservation,
                            self._redact(response_body),
                            {
                                k: self._redact(v.encode()).decode()
                                for k, v in getattr(response, "headers", {}).items()
                            },
                            response.status,
                        )
                return self._redact(response_body)
            except urllib.error.HTTPError as caught:
                error = caught
                metadata["status"] = caught.code
                try:
                    response_body = caught.read()
                finally:
                    caught.close()
                retryable = caught.code == 429 or 500 <= caught.code <= 599
                if self.budget and reservation is not None:
                    self.budget.reconcile(
                        reservation,
                        self._redact(response_body),
                        {
                            k: self._redact(v.encode()).decode()
                            for k, v in (caught.headers or {}).items()
                        },
                        caught.code,
                    )
                retry_after = (
                    caught.headers.get("Retry-After") if caught.headers else None
                )
            except (
                urllib.error.URLError,
                OSError,
                http.client.HTTPException,
            ) as caught:
                error = caught
                retryable = True
            finally:
                metadata["latency_seconds"] = time.monotonic() - started
                if error is not None:
                    metadata["error_type"] = type(error).__name__
                    if retryable and attempt + 1 < attempts:
                        if self.api_style == "gemini":
                            delay = 15 * 2**attempt
                        else:
                            delay = self.backoff_seconds * 2**attempt
                            if retry_after is not None:
                                try:
                                    requested = float(retry_after)
                                    if math.isfinite(requested):
                                        delay = max(delay, requested)
                                except ValueError:
                                    pass
                            delay = min(delay, self.max_backoff_seconds)
                    metadata["retry_delay_seconds"] = delay
                saved_body = self._redact(response_body)
                if reservation is not None:
                    metadata["budget"] = reservation
                stem.with_suffix(".response.txt").write_bytes(saved_body)
                stem.with_suffix(".meta.json").write_text(
                    self._redact(
                        json.dumps(metadata, ensure_ascii=False, indent=2).encode()
                    ).decode(),
                    encoding="utf-8",
                )
            if not retryable or attempt + 1 == attempts:
                status = metadata.get("status", "network error")
                detail = saved_body.decode("utf-8", errors="replace")[:2000]
                raise LLMTransportError(
                    f"LLM HTTP request failed: {status}",
                    status=metadata.get("status"),
                    detail=detail,
                ) from None
            if self.api_style == "gemini":
                LOG.warning(
                    "Gemini HTTP %s; retry %s/%s in %ss",
                    metadata.get("status", "network error"),
                    attempt + 1,
                    self.gemini_retries,
                    delay,
                )
            remaining = delay
            while remaining > 0:
                pause = min(remaining, 60)
                time.sleep(pause)
                remaining -= pause
        raise AssertionError("unreachable")


def chat(
    prompt: str, system: str = "", temperature: float = 0, seed: int | None = None
) -> str:
    return LLMClient.from_env().chat(prompt, system, temperature, seed)


def chat_json(
    prompt: str,
    system: str = "",
    temperature: float = 0,
    seed: int | None = None,
    *,
    schema: JSONObject,
    schema_name: str = "response",
    max_attempts: int | None = None,
) -> JSONValue:
    return LLMClient.from_env().chat_json(
        prompt,
        system,
        temperature,
        seed,
        schema=schema,
        schema_name=schema_name,
        max_attempts=max_attempts,
    )
