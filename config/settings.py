"""Explicit environment loading; importing this module has no side effects."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
VALID_LLM_JSON_MODES: tuple[str, ...] = ("off", "schema")
DEFAULT_LLM_JSON_MODE = "off"
DEFAULT_LLM_JSON_SCHEMA_STRIP: tuple[str, ...] = ("uniqueItems",)


class SettingsError(ValueError):
    """Missing or invalid environment configuration."""


def resolve_llm_json_schema_strip(
    environ: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Resolve JSON Schema keywords stripped from wire response_format (default: uniqueItems)."""
    env = os.environ if environ is None else environ
    if "LLM_JSON_SCHEMA_STRIP" not in env:
        return DEFAULT_LLM_JSON_SCHEMA_STRIP
    raw = env["LLM_JSON_SCHEMA_STRIP"].strip()
    if not raw:
        return ()
    return tuple(dict.fromkeys(part.strip() for part in raw.split(",") if part.strip()))


def strip_schema_keywords(
    schema: Mapping[str, Any], strip_keywords: Sequence[str]
) -> dict[str, Any]:
    """Return a deep copy of ``schema`` without ``strip_keywords`` at any nesting level."""
    drop = frozenset(strip_keywords)

    def _clean(node: Any, *, preserve_dict_keys: bool = False) -> Any:
        if isinstance(node, Mapping):
            cleaned: dict[str, Any] = {}
            for key, value in node.items():
                if not preserve_dict_keys and key in drop:
                    continue
                cleaned[key] = _clean(value, preserve_dict_keys=(key == "properties"))
            return cleaned
        if isinstance(node, list):
            return [_clean(item) for item in node]
        return node

    result = _clean(schema)
    assert isinstance(result, dict)
    return result


def wire_schema_sha256(wire_schema: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest of a wire JSON Schema."""
    canonical = json.dumps(
        wire_schema, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def resolve_llm_json_mode(
    environ: Mapping[str, str] | None = None,
    *,
    api_style: str | None = None,
) -> str:
    """Resolve and validate LLM_JSON_MODE (off|schema; schema requires openai)."""
    env = os.environ if environ is None else environ
    raw = env.get("LLM_JSON_MODE", "").strip().lower()
    mode = raw or DEFAULT_LLM_JSON_MODE
    if mode not in VALID_LLM_JSON_MODES:
        raise SettingsError(
            f"Invalid LLM_JSON_MODE: {mode!r}; expected one of: "
            + ", ".join(VALID_LLM_JSON_MODES)
        )
    if api_style is None:
        api_style = (
            env.get("LLM_API_STYLE") or env.get("OLLAMA_API_STYLE", "ollama")
        ).strip()
    if mode == "schema" and api_style != "openai":
        raise SettingsError(
            f"LLM_JSON_MODE='schema' requires LLM_API_STYLE='openai', got {api_style!r}"
        )
    return mode


@dataclass(frozen=True)
class LLMSettings:
    url: str
    model: str
    api_style: str
    google_api_key: str = field(default="", repr=False)

    api_key: str = field(default="", repr=False)
    json_mode: str = DEFAULT_LLM_JSON_MODE
    json_schema_strip: tuple[str, ...] = DEFAULT_LLM_JSON_SCHEMA_STRIP

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> LLMSettings:
        env = os.environ if environ is None else environ
        url = (env.get("LLM_URL") or env.get("OLLAMA_URL", "")).strip()
        model = (
            env.get("LLM_MODEL") or env.get("OLLAMA_MODEL", "gemma4:31b-cloud")
        ).strip()
        style = (
            env.get("LLM_API_STYLE") or env.get("OLLAMA_API_STYLE", "ollama")
        ).strip()
        if not url:
            raise SettingsError(
                "Missing required environment variable: LLM_URL (or OLLAMA_URL)"
            )
        if not model:
            raise SettingsError("LLM_MODEL / OLLAMA_MODEL must not be empty")
        if style not in {"ollama", "openai", "gemini"}:
            raise SettingsError(
                "LLM_API_STYLE / OLLAMA_API_STYLE must be ollama, openai, or gemini"
            )
        key = env.get("GOOGLE_API_KEY", "").strip()
        if style == "gemini" and not key:
            raise SettingsError("Missing required environment variable: GOOGLE_API_KEY")
        key_name = env.get("LLM_API_KEY_ENV", "").strip()
        if key_name and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key_name):
            raise SettingsError("LLM_API_KEY_ENV must name an environment variable")
        api_key = env.get(key_name, "").strip() if key_name else ""
        if style == "openai" and key_name and not api_key:
            raise SettingsError(f"Missing required environment variable: {key_name}")
        if env.get("LLM_PROVIDER", "").strip() == "groq" and (
            style != "openai" or not key_name
        ):
            raise SettingsError("Groq requires openai style and LLM_API_KEY_ENV")
        json_mode = resolve_llm_json_mode(env, api_style=style)
        json_schema_strip = resolve_llm_json_schema_strip(env)
        return cls(
            url,
            model,
            style,
            key,
            api_key,
            json_mode=json_mode,
            json_schema_strip=json_schema_strip,
        )


@dataclass(frozen=True)
class Settings:
    ollama_url: str
    judge_url: str
    judge_api_key: str = field(repr=False)
    openr1_root: Path
    ollama_model: str = "gemma4:31b-cloud"
    ollama_api_style: str = "ollama"
    llm_url: str = ""
    llm_model: str = ""
    llm_api_style: str = ""
    google_api_key: str = field(default="", repr=False)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if environ is None else environ
        required = ("JUDGE_URL", "JUDGE_API_KEY", "OPENR1_ROOT")
        missing = [name for name in required if not env.get(name, "").strip()]
        if not (env.get("LLM_URL") or env.get("OLLAMA_URL", "")).strip():
            missing.insert(0, "LLM_URL (or OLLAMA_URL)")
        if missing:
            raise SettingsError(
                "Missing required environment variables: " + ", ".join(missing)
            )

        llm = LLMSettings.from_env(env)

        return cls(
            ollama_url=env.get("OLLAMA_URL", llm.url).strip(),
            judge_url=env["JUDGE_URL"].strip(),
            judge_api_key=env["JUDGE_API_KEY"].strip(),
            openr1_root=(
                REPO_ROOT / Path(env["OPENR1_ROOT"].strip()).expanduser()
            ).resolve(),
            ollama_model=env.get("OLLAMA_MODEL", llm.model).strip(),
            ollama_api_style=env.get("OLLAMA_API_STYLE", llm.api_style).strip(),
            llm_url=llm.url,
            llm_model=llm.model,
            llm_api_style=llm.api_style,
            google_api_key=llm.google_api_key,
        )


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    return Settings.from_env(environ)


def main() -> int:
    try:
        load_settings()
    except SettingsError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2
    print("Configuration is valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
