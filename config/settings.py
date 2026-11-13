"""Explicit environment loading; importing this module has no side effects."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class SettingsError(ValueError):
    """Missing or invalid environment configuration."""


@dataclass(frozen=True)
class LLMSettings:
    url: str
    model: str
    api_style: str
    google_api_key: str = field(default="", repr=False)

    api_key: str = field(default="", repr=False)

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
        return cls(url, model, style, key, api_key)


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
