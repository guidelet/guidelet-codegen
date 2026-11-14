"""Aggregate provider usage, HTTP timings and separate local budget snapshots."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

type TokenKey = Literal[
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "input_tokens",
    "answer_tokens",
    "thought_tokens",
    "output_tokens",
    "total_tokens",
]
type CounterKey = Literal[
    "requests",
    "status_500",
    "status_429",
    "status_503",
    "interrupted_attempts",
    "unknown_latency_attempts",
    "http_seconds",
    "backoff_seconds",
    "usage_responses",
    "unknown_usage_attempts",
    "ledger_attempts",
    "ledger_reserved_tokens",
    "ledger_estimated_input_tokens",
    "ledger_charged_tokens",
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "input_tokens",
    "answer_tokens",
    "thought_tokens",
    "output_tokens",
    "total_tokens",
]


class UsageCounters(TypedDict):
    requests: int
    status_500: int
    status_429: int
    status_503: int
    interrupted_attempts: int
    unknown_latency_attempts: int
    http_seconds: float
    backoff_seconds: float
    usage_responses: int
    unknown_usage_attempts: int
    ledger_attempts: int
    ledger_reserved_tokens: int | None
    ledger_estimated_input_tokens: int | None
    ledger_charged_tokens: int | None
    token_responses: dict[TokenKey, int]
    prompt_tokens: int | None
    completion_tokens: int | None
    reasoning_tokens: int | None
    input_tokens: int | None
    answer_tokens: int | None
    thought_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None


class UsageSummary(TypedDict):
    by_step: dict[str, UsageCounters]
    totals: UsageCounters
    token_semantics: str


def read_object(path: Path) -> dict[str, Any]:
    """Read a JSON transport artifact without depending on successful generation."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except FileNotFoundError, ValueError:
        return {}


def token_count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def response_tokens(
    metadata: dict[str, Any], parsed: dict[str, Any], response: dict[str, Any]
) -> dict[TokenKey, int]:
    """Normalize provider usage, independently of envelope/content/finish validation."""
    gemini = parsed.get("usageMetadata", response.get("usageMetadata"))
    if metadata.get("api_style") != "openai" and isinstance(gemini, dict) and gemini:
        result: dict[TokenKey, int] = {}
        for source, target in (
            ("promptTokenCount", "input_tokens"),
            ("candidatesTokenCount", "answer_tokens"),
            ("thoughtsTokenCount", "thought_tokens"),
            ("totalTokenCount", "total_tokens"),
        ):
            count = token_count(gemini.get(source, 0))
            if count is not None:
                result[cast(TokenKey, target)] = count
        if "answer_tokens" in result and "thought_tokens" in result:
            result["output_tokens"] = result["answer_tokens"] + result["thought_tokens"]
        for source, target in (
            ("input_tokens", "prompt_tokens"),
            ("output_tokens", "completion_tokens"),
            ("thought_tokens", "reasoning_tokens"),
        ):
            if source in result:
                result[cast(TokenKey, target)] = result[source]
        return result
    usage = response.get("usage")
    if metadata.get("api_style") not in (None, "openai") or not isinstance(usage, dict):
        return {}
    result = {}
    for source, target in (
        ("prompt_tokens", "input_tokens"),
        ("completion_tokens", "output_tokens"),
        ("total_tokens", "total_tokens"),
    ):
        count = token_count(usage.get(source))
        if count is not None:
            result[cast(TokenKey, source)] = count
            result[cast(TokenKey, target)] = count
    details = usage.get("completion_tokens_details")
    reasoning = (
        token_count(details.get("reasoning_tokens"))
        if isinstance(details, dict)
        else None
    )
    if reasoning is None:
        reasoning = token_count(usage.get("reasoning_tokens"))
    if reasoning is not None:
        result["reasoning_tokens"] = result["thought_tokens"] = reasoning
        completion = result.get("completion_tokens")
        if completion is not None and reasoning <= completion:
            result["answer_tokens"] = completion - reasoning
    return result


def summarize_raw(raw_dir: Path) -> UsageSummary:
    fields: tuple[TokenKey, ...] = (
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "input_tokens",
        "answer_tokens",
        "thought_tokens",
        "output_tokens",
        "total_tokens",
    )

    def empty() -> UsageCounters:
        # The literal plus the fixed token-key tuple supplies every counter.
        return cast(
            UsageCounters,
            {
                "requests": 0,
                "status_500": 0,
                "status_429": 0,
                "status_503": 0,
                "interrupted_attempts": 0,
                "unknown_latency_attempts": 0,
                "http_seconds": 0.0,
                "backoff_seconds": 0.0,
                "usage_responses": 0,
                "unknown_usage_attempts": 0,
                "ledger_attempts": 0,
                "ledger_reserved_tokens": None,
                "ledger_estimated_input_tokens": None,
                "ledger_charged_tokens": None,
                "token_responses": {field: 0 for field in fields},
                **{field: None for field in fields},
            },
        )

    by_step: dict[str, UsageCounters] = {step: empty() for step in ("P2", "P3", "P5")}
    field: CounterKey
    for path in raw_dir.rglob("*.meta.json"):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        stage = metadata.get("step", "unassigned")
        data = by_step.setdefault(stage, empty())
        data["requests"] += 1
        data["status_500"] += metadata.get("status") == 500
        data["status_429"] += metadata.get("status") == 429
        data["status_503"] += metadata.get("status") == 503
        data["interrupted_attempts"] += bool(metadata.get("interrupted"))
        data["unknown_latency_attempts"] += bool(metadata.get("latency_unknown"))
        data["http_seconds"] += metadata.get("latency_seconds", 0)
        data["backoff_seconds"] += metadata.get("retry_delay_seconds", 0)
        stem = path.name.removesuffix(".meta.json")
        parsed = read_object(path.with_name(stem + ".parsed.json"))
        response = (
            {}
            if metadata.get("api_style") != "openai" and parsed.get("usageMetadata")
            else read_object(path.with_name(stem + ".response.txt"))
        )
        values = response_tokens(metadata, parsed, response)
        if values:
            data["usage_responses"] += 1
        else:
            data["unknown_usage_attempts"] += 1
        for field, count in values.items():
            data[field] = (data[field] or 0) + count
            data["token_responses"][field] += 1
        reservation = metadata.get("budget")
        if isinstance(reservation, dict):
            data["ledger_attempts"] += 1
            for source, target in (
                ("reserved", "ledger_reserved_tokens"),
                ("input_estimate", "ledger_estimated_input_tokens"),
                ("charged", "ledger_charged_tokens"),
            ):
                ledger_count = token_count(reservation.get(source))
                if ledger_count is not None:
                    key = cast(CounterKey, target)
                    data[key] = (data[key] or 0) + ledger_count
    totals = empty()
    for data in by_step.values():
        # empty() constructs exactly the keys enumerated by CounterKey.
        for field in cast(
            Iterable[CounterKey], (key for key in totals if key != "token_responses")
        ):
            value = data[field]
            if value is not None:
                totals[field] = (totals[field] or 0) + value
        for token in fields:
            totals["token_responses"][token] += data["token_responses"][token]
    return {
        "by_step": by_step,
        "totals": totals,
        "token_semantics": (
            "OpenAI: prompt_tokens=input; completion_tokens=output (already includes reasoning); "
            "reasoning_tokens is a subset, from completion_tokens_details.reasoning_tokens "
            "or provider usage.reasoning_tokens, never added to completion/total. "
            "answer=completion-reasoning only when both are known and consistent. "
            "Gemini: input=promptTokenCount; answer=candidatesTokenCount; "
            "thought=thoughtsTokenCount; output=answer+thought; total=provider totalTokenCount; "
            "missing Gemini counters within usageMetadata retain historical zero semantics. "
            "OpenAI missing/invalid counters remain unknown, not zero. Numeric sums cover only "
            "known counters; token_responses gives per-counter coverage across HTTP attempts. "
            "Ledger reservation/input estimates/charges are separate accounting snapshots, "
            "not extra provider usage. Each raw attempt is counted once, recomputed on resume."
        ),
    }


# Historical manifests contain heterogeneous, extensible run metadata.
def report_section(manifest: dict[str, Any]) -> str:
    if manifest.get("provider") == "google-ai-studio":
        model_line = "Model: Gemma 4 31B qua Google AI Studio; module sinh test dùng cùng model qua Ollama Cloud"
    else:
        model_line = f"Model: {manifest.get('model')} via {manifest.get('provider')}"
    lines = [
        "",
        model_line,
        "",
        f"Model ID: `{manifest.get('model')}`; api_style: `{manifest.get('api_style')}`; thinking: `{manifest.get('thinking')}`.",
        "",
        "| Step | HTTP attempts | Prompt/input tokens | Completion/output tokens (incl. reasoning) | Reasoning/thought tokens (subset) | API total tokens | HTTP seconds | Backoff scheduled seconds | 500 / 503 / 429 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    usage = manifest.get("llm_usage", {})
    for step, data in list(usage.get("by_step", {}).items()) + [
        ("TOTAL", usage.get("totals", {}))
    ]:

        def val(name: str, data: Mapping[str, Any] = data) -> object:
            value = data.get(name)
            if value is None:
                return "N/A"
            coverage = data.get("token_responses", {}).get(name)
            attempts = data.get("requests", 0)
            return (
                f"{value} (partial {coverage}/{attempts})"
                if coverage is not None and coverage < attempts
                else value
            )

        lines.append(
            f"| {step} | {val('requests')} | {val('input_tokens')} | {val('output_tokens')} | {val('thought_tokens')} | {val('total_tokens')} | {data.get('http_seconds', 0):.3f} | {data.get('backoff_seconds', 0):.0f} | {data.get('status_500', 0)} / {data.get('status_503', 0)} / {data.get('status_429', 0)} |"
        )
    estimated = any(
        item.get("elapsed_seconds_estimated") for item in manifest.get("executions", [])
    )
    label = (
        "Run wall time (includes timestamp estimate for interrupted execution)"
        if estimated
        else "Measured run wall time (all executions)"
    )
    lines += [
        "",
        f"{label}: {manifest.get('wall_time_seconds', 0):.3f} seconds.",
        f"End-to-end elapsed including gaps between executions: {manifest.get('end_to_end_seconds', 0):.3f} seconds.",
        "Token totals are known provider-reported sums across all attempts, including failed parses and abnormal finish reasons. N/A means unknown, not zero; partial cells show counter coverage. HTTP latency includes failed attempts; backoff is separate.",
        "OpenAI completion/output tokens already include reasoning; the reasoning column is a subset and is never added again to completion or total. Gemini output remains answer plus thought tokens.",
        "",
        "| Step | Responses with known usage | Attempts with unknown usage | Ledger attempts | Reserved tokens (estimate + cap) | Estimated input tokens | Ledger charged tokens (actual or conservative reservation) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for step, data in list(usage.get("by_step", {}).items()) + [
        ("TOTAL", usage.get("totals", {}))
    ]:
        ledger = [
            data.get(key) if data.get(key) is not None else "N/A"
            for key in (
                "ledger_reserved_tokens",
                "ledger_estimated_input_tokens",
                "ledger_charged_tokens",
            )
        ]
        lines.append(
            f"| {step} | {data.get('usage_responses', 0)} | {data.get('unknown_usage_attempts', 0)} | {data.get('ledger_attempts', 0)} | {ledger[0]} | {ledger[1]} | {ledger[2]} |"
        )
    lines.append(
        "Ledger columns describe only this run's raw-attempt accounting snapshots; they are not provider usage totals or account-wide ledger totals. Reservations and charges are not added to the API token counts."
    )
    totals = usage.get("totals", {})
    if totals.get("unknown_latency_attempts"):
        lines.append(
            f"Interrupted attempts: {totals.get('interrupted_attempts', 0)}; unknown HTTP latencies: {totals['unknown_latency_attempts']}. Timing for these attempts is incomplete; token-counter coverage is reported above."
        )
    return "\n".join(lines) + "\n"
