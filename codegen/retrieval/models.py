"""Pydantic boundary schemas and error types for JSONL reference retrieval (R1)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

from codegen.grounding import GroundingConfigError, GroundingError

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class RetrievalError(GroundingError):
    """Base error for reference retrieval loading, validation, or configuration."""


class RetrievalConfigError(GroundingConfigError, RetrievalError):
    """Invalid retrieval configuration or unmapped target language."""


class ReferenceSchemaError(RetrievalError):
    """Invalid JSON or Pydantic schema violation on a specific JSONL line."""

    def __init__(self, path: Path, line_number: int, detail: str) -> None:
        self.path = path
        self.line_number = line_number
        self.detail = detail
        super().__init__(f"{path}:{line_number}: {detail}")


class ManifestIntegrityError(RetrievalError):
    """Invalid manifest schema, missing required manifest, or SHA-256/row mismatch."""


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
    """Pydantic boundary schema for a sidecar manifest JSON file.

    Requires only the output file SHA-256 and row count; exact metadata field
    names will be finalized once the real EXPORT manifest is available.
    """

    model_config = ConfigDict(extra="ignore")

    row_count: int = Field(ge=0)
    sha256: StrictStr
    file: StrictStr | None = None
    source: StrictStr | None = None
    exported_at: StrictStr | None = None

    @field_validator("file", "source", "exported_at")
    @classmethod
    def _validate_optional_nonblank(cls, value: str | None) -> str | None:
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
