"""Aggregate only provider-reported usage and locally measured HTTP timings."""

from __future__ import annotations

import json
from pathlib import Path


def summarize_raw(raw_dir: Path) -> dict:
    fields = (
        "input_tokens",
        "answer_tokens",
        "thought_tokens",
        "output_tokens",
        "total_tokens",
    )

    def empty() -> dict:
        return {
            "requests": 0,
            "status_500": 0,
            "status_429": 0,
            "status_503": 0,
            "interrupted_attempts": 0,
            "unknown_latency_attempts": 0,
            "http_seconds": 0.0,
            "backoff_seconds": 0.0,
            "usage_responses": 0,
            **{field: None for field in fields},
        }

    by_step = {step: empty() for step in ("P2", "P3", "P5")}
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
        parsed_path = path.with_name(
            path.name.removesuffix(".meta.json") + ".parsed.json"
        )
        if not parsed_path.exists():
            continue
        parsed = json.loads(parsed_path.read_text(encoding="utf-8"))
        usage = parsed.get("usageMetadata")
        if not isinstance(usage, dict) or not usage:
            continue
        data["usage_responses"] += 1
        values = {
            "input_tokens": usage.get("promptTokenCount", 0),
            "answer_tokens": usage.get("candidatesTokenCount", 0),
            "thought_tokens": usage.get("thoughtsTokenCount", 0),
            "total_tokens": usage.get("totalTokenCount", 0),
        }
        values["output_tokens"] = values["answer_tokens"] + values["thought_tokens"]
        for field, count in values.items():
            data[field] = (data[field] or 0) + count
    totals = empty()
    for data in by_step.values():
        for field in totals:
            value = data[field]
            if value is not None:
                totals[field] = (totals[field] or 0) + value
    return {
        "by_step": by_step,
        "totals": totals,
        "token_semantics": "input=promptTokenCount; answer=candidatesTokenCount; output=answer+thoughtsTokenCount; total=provider totalTokenCount. Missing counters within usageMetadata count as zero; no usageMetadata means unknown.",
    }


def report_section(manifest: dict) -> str:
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
        "| Step | HTTP attempts | Input tokens | Output tokens (incl. thought) | Thought tokens | API total tokens | HTTP seconds | Backoff scheduled seconds | 500 / 503 / 429 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    usage = manifest.get("llm_usage", {})
    for step, data in list(usage.get("by_step", {}).items()) + [
        ("TOTAL", usage.get("totals", {}))
    ]:

        def val(name: str, data: dict = data) -> object:
            return data.get(name) if data.get(name) is not None else "N/A"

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
        "Token totals include every response with usageMetadata, including failed parses and abnormal finish reasons. HTTP latency includes failed attempts; backoff is separate.",
    ]
    totals = usage.get("totals", {})
    if totals.get("unknown_latency_attempts"):
        lines.append(
            f"Interrupted attempts: {totals.get('interrupted_attempts', 0)}; unknown HTTP latencies: {totals['unknown_latency_attempts']}. These attempts have no measured latency/token usage; token totals may be incomplete."
        )
    return "\n".join(lines) + "\n"
