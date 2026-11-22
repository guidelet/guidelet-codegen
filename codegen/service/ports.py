"""Ports the job service depends on; adapters live elsewhere (A1)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from codegen.service.schemas import (
    Approach,
    ApproachRequestBody,
    DependencyHealth,
    Job,
)


class GenerationError(Exception):
    """Generator failure mapped to a stable public error code."""

    code = "INTERNAL"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class JudgeUnavailableError(GenerationError):
    code = "JUDGE_UNAVAILABLE"


class LLMUnavailableError(GenerationError):
    code = "LLM_UNAVAILABLE"


class QuotaExhaustedError(GenerationError):
    code = "QUOTA_EXHAUSTED"


class InvalidProblemError(GenerationError):
    code = "INVALID_PROBLEM"


class ReferencesUnavailableError(GenerationError):
    code = "REFERENCES_UNAVAILABLE"


class StorageUnavailableError(GenerationError):
    code = "INTERNAL"


@dataclass(frozen=True)
class GenerationOutcome:
    approaches: list[Approach]
    model_id: str
    revision: str | None = None
    serving_mode: str | None = None
    prompt_version: str | None = None
    reference_provider: str | None = None
    reference_ids: list[str] = field(default_factory=list)
    extra: dict[str, str] = field(default_factory=dict)


class ApproachGenerator(Protocol):
    def generate(self, request: ApproachRequestBody) -> GenerationOutcome:
        """Generate approaches; raise a GenerationError subclass on failure."""
        ...


class JobStore(Protocol):
    def save(self, job: Job) -> None: ...

    def get(self, job_id: str) -> Job | None: ...

    def all(self) -> Iterator[Job]: ...


class JudgeHealthProbe(Protocol):
    def check(self) -> DependencyHealth: ...


class Clock(Protocol):
    def now(self) -> datetime: ...
