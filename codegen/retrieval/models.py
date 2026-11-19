"""Domain models, Pydantic boundary schemas, and port protocol for retrieval (R1)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    field_validator,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class RetrievalError(ValueError):
    """Base error for reference retrieval loading, validation, or configuration."""


class RetrievalConfigError(RetrievalError):
    """Invalid retrieval configuration or unmapped target language."""


class ReferenceSchemaError(RetrievalError):
    """Invalid JSON or Pydantic schema violation on a specific JSONL line."""

    def __init__(self, path: Path, line_number: int, detail: str) -> None:
        self.path = path
        self.line_number = line_number
        self.detail = detail
        super().__init__(f"{path}:{line_number}: {detail}")


class ManifestIntegrityError(RetrievalError):
    """Invalid manifest schema, missing explicit manifest, or SHA-256/row mismatch."""


def _require_nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("String value must not be blank")
    return value


def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("Boolean is not valid for integer field")
    return value


class ReferenceRecord(BaseModel):
    """Pydantic boundary schema for one line of a references JSONL file."""

    model_config = ConfigDict(extra="ignore")

    problem_id: StrictStr
    source: StrictStr
    source_submission_id: StrictStr
    language: StrictStr
    code: StrictStr
    quality_tier: StrictStr | None = None

    @field_validator("problem_id", "source", "source_submission_id", "language", "code")
    @classmethod
    def _validate_required_nonblank(cls, value: str) -> str:
        return _require_nonblank(value)

    @field_validator("quality_tier")
    @classmethod
    def _validate_optional_nonblank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_nonblank(value)


class ReferenceManifest(BaseModel):
    """Pydantic boundary schema for an optional sidecar manifest JSON file."""

    model_config = ConfigDict(extra="ignore")

    source: StrictStr
    exported_at: StrictStr = Field(
        validation_alias=AliasChoices("exported_at", "created_at", "timestamp")
    )
    row_count: int = Field(
        ge=0,
        validation_alias=AliasChoices("row_count", "line_count", "count", "num_rows"),
    )
    sha256: StrictStr
    file: StrictStr | None = None

    @field_validator("source", "exported_at")
    @classmethod
    def _validate_nonblank_str(cls, value: str) -> str:
        return _require_nonblank(value)

    @field_validator("file")
    @classmethod
    def _validate_optional_file(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_nonblank(value)

    @field_validator("row_count", mode="before")
    @classmethod
    def _validate_row_count(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not _SHA256_RE.fullmatch(normalized):
            raise ValueError("sha256 must be a 64-character hexadecimal string")
        return normalized


@dataclass(frozen=True)
class ReferenceSolution:
    """One selected (and possibly truncated) reference solution for prompting."""

    problem_id: str
    source: str
    source_submission_id: str
    language: str
    code: str
    quality_tier: str | None
    truncated: bool = False
    original_chars: int | None = None

    @property
    def reference_id(self) -> str:
        """Stable identifier combining source and submission ID."""
        return f"{self.source}:{self.source_submission_id}"


@dataclass(frozen=True)
class ReferenceSelection:
    """Result of retrieving reference solutions for one problem and language."""

    problem_id: str
    language: str
    solutions: tuple[ReferenceSolution, ...]
    reference_ids: tuple[str, ...]
    truncated: bool
    total_chars: int


class ReferenceProvider(Protocol):
    """Port protocol for retrieving reference solutions by problem and language.

    Designed to align with Lane A's ``codegen.grounding.ReferenceProvider``.
    """

    name: str

    def get_references(
        self, problem_id: str, *, language: str
    ) -> list[ReferenceSolution]: ...
