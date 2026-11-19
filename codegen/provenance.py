"""Shared LLM provenance resolution for pilot runs, H1 repair loops, and facade calls."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime

SERVING_MODES: dict[str, str] = {
    "gemini": "api",
    "openai": "api",
    "ollama": "api",
}

PROVIDER_SERVING_MODES: dict[str, str] = {
    "vllm": "self-hosted-vllm",
    "gemini": "api",
    "google-ai-studio": "api",
    "groq": "api",
    "openai": "api",
    "ollama": "api",
}


class ProvenanceError(ValueError):
    """Invalid model provenance configuration or non-timezone-aware clock."""


@dataclass(frozen=True)
class LLMProvenance:
    """Resolved model identity, serving mode, revision, and optional quantization."""

    model_id: str
    api_style: str
    provider: str
    serving_mode: str
    revision: str
    quantization: str | None = None


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime for provenance."""
    return datetime.now(UTC)


def resolve_serving_mode(api_style: str, provider: str | None = None) -> str:
    """Map an ``api_style`` (and optional ``provider``) to ``serving_mode`` without fallback."""
    style_mode = SERVING_MODES.get(api_style)
    if style_mode is None:
        supported = ", ".join(sorted(SERVING_MODES))
        raise ProvenanceError(
            f"Unsupported api_style {api_style!r} for serving_mode; "
            f"expected one of: {supported}"
        )
    if provider is not None and provider.strip():
        normalized = provider.strip()
        provider_mode = PROVIDER_SERVING_MODES.get(normalized)
        if provider_mode is None:
            supported_providers = ", ".join(sorted(PROVIDER_SERVING_MODES))
            raise ProvenanceError(
                f"Unsupported LLM_PROVIDER {normalized!r} for serving_mode; "
                f"expected one of: {supported_providers}"
            )
        return provider_mode
    return style_mode


def resolve_llm_identity(env: Mapping[str, str]) -> tuple[str, str, str, str]:
    """Resolve ``(model, api_style, provider, serving_mode)`` from ``env``."""
    model = env.get("LLM_MODEL") or env.get("OLLAMA_MODEL", "gemma4:31b-cloud")
    if not model.strip():
        raise ProvenanceError("Configured LLM model must not be empty")
    style = env.get("LLM_API_STYLE") or env.get("OLLAMA_API_STYLE", "ollama")
    style_mode = resolve_serving_mode(style)
    explicit_provider = env.get("LLM_PROVIDER", "").strip()
    if explicit_provider:
        serving_mode = resolve_serving_mode(style, explicit_provider)
        provider = explicit_provider
    else:
        provider = "google-ai-studio" if style == "gemini" else style
        serving_mode = style_mode
    return model, style, provider, serving_mode


def format_revision(
    model_id: str,
    current: datetime,
    *,
    model_revision: str | None = None,
) -> str:
    """Format model revision as ``"<model_id>@<model_revision>"`` or UTC date."""
    if not model_id.strip():
        raise ProvenanceError("model_id must not be empty")
    if model_revision is not None:
        normalized_rev = model_revision.strip()
        if not normalized_rev:
            raise ProvenanceError("LLM_MODEL_REVISION must not be empty")
        return f"{model_id}@{normalized_rev}"
    if current.tzinfo is None or current.utcoffset() is None:
        raise ProvenanceError("Injected clock must return a timezone-aware datetime")
    utc_date = current.astimezone(UTC).strftime("%Y-%m-%d")
    return f"{model_id}@{utc_date}"


def resolve_llm_provenance(
    env: Mapping[str, str],
    clock: Callable[[], datetime] = utc_now,
) -> LLMProvenance:
    """Resolve full LLM provenance including mandatory self-hosted vLLM metadata."""
    model, style, provider, serving_mode = resolve_llm_identity(env)
    raw_revision = env.get("LLM_MODEL_REVISION", "").strip()
    raw_quantization = env.get("LLM_QUANTIZATION", "").strip()
    if provider == "vllm":
        if not raw_revision:
            raise ProvenanceError(
                "Missing required LLM_MODEL_REVISION when LLM_PROVIDER='vllm'"
            )
        if not raw_quantization:
            raise ProvenanceError(
                "Missing required LLM_QUANTIZATION when LLM_PROVIDER='vllm'"
            )
        revision = format_revision(model, clock(), model_revision=raw_revision)
        quantization: str | None = raw_quantization
    else:
        revision = format_revision(model, clock())
        quantization = raw_quantization or None
    return LLMProvenance(
        model_id=model,
        api_style=style,
        provider=provider,
        serving_mode=serving_mode,
        revision=revision,
        quantization=quantization,
    )


def format_prompt_version(template_name: str, content: str) -> str:
    """Format ``"<template_name>@<sha256[:12]>"`` from template text."""
    if not template_name.strip():
        raise ProvenanceError("template_name must not be empty")
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    return f"{template_name}@{digest}"
