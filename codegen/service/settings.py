"""Service configuration: the only module in ``codegen.service`` reading the environment."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path


class ServiceSettingsError(ValueError):
    """Missing or invalid service configuration."""


def _int(env: Mapping[str, str], name: str, default: int, low: int, high: int) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ServiceSettingsError(f"{name} must be an integer") from exc
    if not low <= value <= high:
        raise ServiceSettingsError(f"{name} must be in [{low}, {high}]")
    return value


def _float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ServiceSettingsError(f"{name} must be a number") from exc
    if value <= 0:
        raise ServiceSettingsError(f"{name} must be positive")
    return value


@dataclass(frozen=True)
class ServiceSettings:
    api_key: str = field(repr=False)
    job_dir: Path
    queue_max: int
    judge_url: str
    judge_health_path: str
    judge_timeout_s: float
    model_id: str
    judge_api_key: str = field(repr=False)
    run_dir: Path = Path("/data/runs")
    harness_rounds: int = 1
    references_n: int = 2
    references_file: Path | None = None
    llm_provider: str | None = None
    llm_model_revision: str | None = None
    llm_quantization: str | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> ServiceSettings:
        env = os.environ if environ is None else environ
        api_key = env.get("SERVICE_API_KEY", "").strip()
        if len(api_key) < 32:
            raise ServiceSettingsError("SERVICE_API_KEY must be set (>= 32 chars)")
        judge_url = env.get("JUDGE_URL", "").strip().rstrip("/")
        if not judge_url:
            raise ServiceSettingsError(
                "Missing required environment variable: JUDGE_URL"
            )
        judge_api_key = env.get("JUDGE_API_KEY", "").strip()
        if not judge_api_key:
            raise ServiceSettingsError(
                "Missing required environment variable: JUDGE_API_KEY"
            )
        model_id = env.get("LLM_MODEL", "").strip()
        if not model_id:
            raise ServiceSettingsError(
                "Missing required environment variable: LLM_MODEL"
            )
        raw_refs_file = env.get("SERVICE_REFERENCES_FILE", "").strip()
        references_file = Path(raw_refs_file) if raw_refs_file else None
        health_path = (
            env.get("SERVICE_JUDGE_HEALTH_PATH", "/healthz").strip() or "/healthz"
        )
        if not health_path.startswith("/"):
            health_path = "/" + health_path
        return cls(
            api_key=api_key,
            job_dir=Path(
                env.get("SERVICE_JOB_DIR", "/data/jobs").strip() or "/data/jobs"
            ),
            run_dir=Path(
                env.get("SERVICE_RUN_DIR", "/data/runs").strip() or "/data/runs"
            ),
            queue_max=_int(env, "SERVICE_QUEUE_MAX", 8, 1, 1000),
            judge_url=judge_url,
            judge_health_path=health_path,
            judge_timeout_s=_float(env, "SERVICE_JUDGE_TIMEOUT_S", 3.0),
            model_id=model_id,
            judge_api_key=judge_api_key,
            harness_rounds=_int(env, "SERVICE_HARNESS_ROUNDS", 1, 1, 3),
            references_n=_int(env, "SERVICE_REFERENCES_N", 2, 1, 20),
            references_file=references_file,
            llm_provider=env.get("LLM_PROVIDER", "").strip() or None,
            llm_model_revision=env.get("LLM_MODEL_REVISION", "").strip() or None,
            llm_quantization=env.get("LLM_QUANTIZATION", "").strip() or None,
        )
