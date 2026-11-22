"""Pydantic models for the HTTP contract v1 (see docs/api.md)."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_TEXT = 20_000
MAX_EXAMPLES = 10
MAX_TESTS = 200
MAX_IO = 100_000


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Example(_Strict):
    input: str = Field(max_length=MAX_IO)
    output: str = Field(max_length=MAX_IO)


class Problem(_Strict):
    problem_id: str | None = Field(default=None, min_length=1, max_length=128)
    statement: str = Field(min_length=1, max_length=MAX_TEXT)
    input_format: str = Field(default="", max_length=MAX_TEXT)
    output_format: str = Field(default="", max_length=MAX_TEXT)
    examples: list[Example] = Field(min_length=1, max_length=MAX_EXAMPLES)
    time_limit_ms: int = Field(ge=100, le=20_000)
    memory_limit_mb: int = Field(ge=16, le=2048)
    tests: list[Example] | None = Field(default=None, max_length=MAX_TESTS)

    @field_validator("problem_id")
    @classmethod
    def _nonblank_problem_id(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("problem_id must not be blank")
        return value


class HarnessFeedback(StrEnum):
    VERDICT_ONLY = "verdict_only"
    FAILING_TEST = "failing_test"


class Options(_Strict):
    references: bool = False
    harness: bool = False
    harness_rounds: int | None = Field(default=None, ge=1, le=3)
    harness_feedback: HarnessFeedback | None = None

    @model_validator(mode="after")
    def _feedback_required(self) -> Options:
        if self.harness and self.harness_feedback is None:
            raise ValueError("harness_feedback is required when harness=true")
        return self


class ApproachRequestBody(_Strict):
    problem: Problem
    language: Literal["cpp17", "python3"]
    n_approaches: int = Field(default=1, ge=1, le=5)
    options: Options = Field(default_factory=Options)

    @model_validator(mode="after")
    def _validate_option_requirements(self) -> ApproachRequestBody:
        if self.options.harness and not self.problem.tests:
            raise ValueError("problem.tests must be non-empty when harness=true")
        if self.options.references and not self.problem.problem_id:
            raise ValueError("problem.problem_id is required when references=true")
        return self


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class RoundVerdict(_Strict):
    round: int
    verdict: str | None
    detail: str | None = None


class Approach(_Strict):
    """Fields of schemas/approach.schema.json (P2) plus code and harness rounds."""

    name: str = Field(min_length=1)
    ideaSummary: str = Field(min_length=1)  # noqa: N815 - P2 schema field name
    requiredConcepts: list[str]  # noqa: N815
    prerequisiteLevel: Literal["L1", "L2", "L3", "L4", "L5"]  # noqa: N815
    timeTypical: str = Field(min_length=1)  # noqa: N815
    timeWorst: str = Field(min_length=1)  # noqa: N815
    spaceWorst: str = Field(min_length=1)  # noqa: N815
    expectsFullPass: bool  # noqa: N815
    unmappedConcepts: list[str]  # noqa: N815
    code: str | None = None
    rounds: list[RoundVerdict] = Field(default_factory=list)


class JobResult(_Strict):
    approaches: list[Approach]


class ErrorBody(_Strict):
    code: str
    message: str


class Provenance(_Strict):
    model_id: str | None = None
    revision: str | None = None
    serving_mode: str | None = None
    prompt_version: str | None = None
    reference_provider: str | None = None
    reference_ids: list[str] = Field(default_factory=list)


class Job(_Strict):
    job_id: str
    status: JobStatus
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    request: ApproachRequestBody
    result: JobResult | None = None
    provenance: Provenance = Field(default_factory=Provenance)
    error: ErrorBody | None = None


class JobView(_Strict):
    """Public view of a job: the stored record minus the echoed request."""

    job_id: str
    status: JobStatus
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    result: JobResult | None
    model_id: str | None
    revision: str | None
    serving_mode: str | None
    prompt_version: str | None
    reference_provider: str | None = None
    reference_ids: list[str] = Field(default_factory=list)
    error: ErrorBody | None

    @classmethod
    def of(cls, job: Job) -> JobView:
        return cls(
            job_id=job.job_id,
            status=job.status,
            created_at=job.created_at,
            started_at=job.started_at,
            finished_at=job.finished_at,
            result=job.result,
            error=job.error,
            **job.provenance.model_dump(),
        )


class Accepted(_Strict):
    job_id: str
    status: JobStatus


class ErrorResponse(_Strict):
    error: ErrorBody


class DependencyHealth(_Strict):
    status: Literal["ok", "error"]
    detail: str | None = None


class Health(_Strict):
    status: Literal["ok", "degraded"]
    contract_version: Literal["v1"] = "v1"
    judge: DependencyHealth
    llm: dict[str, str]
    queue_depth: int
