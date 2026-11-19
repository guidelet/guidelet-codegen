"""Validated configuration models and errors for the H1 repair harness."""

from __future__ import annotations

import hashlib
import json

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

DEFAULT_MAX_REPAIR_ROUNDS = 2
DEFAULT_MAX_FEEDBACK_CHARS = 2000
VALID_FEEDBACK_MODES: tuple[str, ...] = ("verdict_only", "failing_test")


class HarnessError(RuntimeError):
    """Base runtime error for the H1 repair harness."""


class HarnessConfigError(ValueError):
    """Invalid, missing, or conflicting H1 harness configuration."""


def _reject_bool(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("Boolean is not valid for integer harness option")
    return value


class HarnessConfig(BaseModel):
    """Pydantic-validated H1 harness configuration (C1).

    ``feedback`` is mandatory and has no default value.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    feedback: str
    max_repair_rounds: int = DEFAULT_MAX_REPAIR_ROUNDS
    max_feedback_chars: int = DEFAULT_MAX_FEEDBACK_CHARS

    def __init__(self, **data: object) -> None:
        try:
            super().__init__(**data)
        except ValidationError as error:
            raise HarnessConfigError(
                f"Invalid harness configuration: {error}"
            ) from error

    @field_validator("feedback")
    @classmethod
    def _validate_feedback(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("harness.feedback is required and must not be empty")
        if normalized not in VALID_FEEDBACK_MODES:
            supported = ", ".join(VALID_FEEDBACK_MODES)
            raise ValueError(
                f"Unsupported harness.feedback {value!r}; expected one of: {supported}"
            )
        return normalized

    @field_validator("max_repair_rounds", "max_feedback_chars", mode="before")
    @classmethod
    def _reject_bool_inputs(cls, value: object) -> object:
        return _reject_bool(value)

    @field_validator("max_repair_rounds")
    @classmethod
    def _validate_max_repair_rounds(cls, value: int) -> int:
        if value < 0:
            raise ValueError("harness.max_repair_rounds must be >= 0")
        return value

    @field_validator("max_feedback_chars")
    @classmethod
    def _validate_max_feedback_chars(cls, value: int) -> int:
        if value < 1:
            raise ValueError("harness.max_feedback_chars must be >= 1")
        return value

    @property
    def feedback_mode(self) -> str:
        """Return the configured feedback strategy identifier."""
        return self.feedback

    def config_sha256(self) -> str:
        """Return a canonical SHA-256 hex digest of this harness configuration."""
        payload = json.dumps(
            {
                "feedback": self.feedback,
                "max_feedback_chars": self.max_feedback_chars,
                "max_repair_rounds": self.max_repair_rounds,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
