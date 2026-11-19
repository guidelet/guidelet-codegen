"""Port and registry for reference-solution grounding (R1)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator


class GroundingError(ValueError):
    """Base error for reference grounding configuration or retrieval failures."""


class GroundingConfigError(GroundingError):
    """Invalid or unregistered reference provider configuration."""


def _require_nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("String value must not be blank")
    return value


class ReferenceSolution(BaseModel):
    """Validated reference solution returned by a ``ReferenceProvider``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    problem_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    source_submission_id: str = Field(min_length=1)
    language: str = Field(min_length=1)
    code: str = Field(min_length=1)
    quality_tier: str | None = None

    @field_validator("problem_id", "source", "source_submission_id", "language", "code")
    @classmethod
    def _validate_nonblank_required(cls, value: str) -> str:
        return _require_nonblank(value)

    @field_validator("quality_tier")
    @classmethod
    def _validate_optional_nonblank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_nonblank(value)


@runtime_checkable
class ReferenceProvider(Protocol):
    """Port for retrieving reference solutions for a problem (R1)."""

    provider_id: str

    def references(self, problem_id: str, limit: int) -> list[ReferenceSolution]:
        """Return up to ``limit`` reference solutions for ``problem_id``."""
        ...


class NullReferenceProvider:
    """Default no-op provider used when R1 reference grounding is disabled."""

    provider_id: str = "null"

    def references(self, problem_id: str, limit: int) -> list[ReferenceSolution]:
        """Return an empty list of references regardless of problem or limit."""
        if limit < 0:
            raise GroundingConfigError("references limit must be non-negative")
        return []


type ReferenceProviderFactory = Callable[..., ReferenceProvider]

REFERENCE_PROVIDER_REGISTRY: dict[str, ReferenceProviderFactory] = {
    "null": lambda **_: NullReferenceProvider(),
}


def register_reference_provider(
    provider_id: str,
    factory: ReferenceProviderFactory,
    *,
    overwrite: bool = False,
) -> None:
    """Register a ``ReferenceProvider`` factory under ``provider_id``."""
    key = provider_id.strip()
    if not key:
        raise GroundingConfigError("provider_id must not be blank")
    if key in REFERENCE_PROVIDER_REGISTRY and not overwrite:
        raise GroundingConfigError(f"Reference provider {key!r} is already registered")
    REFERENCE_PROVIDER_REGISTRY[key] = factory


def resolve_reference_provider(provider_id: str, **kwargs: object) -> ReferenceProvider:
    """Instantiate a registered ``ReferenceProvider`` without silent fallback."""
    key = provider_id.strip()
    factory = REFERENCE_PROVIDER_REGISTRY.get(key)
    if factory is None:
        registered = ", ".join(sorted(REFERENCE_PROVIDER_REGISTRY))
        raise GroundingConfigError(
            f"Reference provider {provider_id!r} is not registered "
            f"(registered: {registered}). Register it before enabling references."
        )
    return factory(**kwargs)


def is_grounding_enabled(provider: ReferenceProvider | None, limit: int) -> bool:
    """Return True only when a non-null provider is configured with ``limit > 0``."""
    if limit < 0:
        raise GroundingConfigError("references limit must be non-negative")
    return (
        provider is not None
        and not isinstance(provider, NullReferenceProvider)
        and provider.provider_id != "null"
        and limit > 0
    )


def format_references_for_prompt(references: Sequence[ReferenceSolution]) -> str:
    """Serialize retrieved ``ReferenceSolution`` models for prompt injection."""
    return json.dumps([item.model_dump() for item in references], ensure_ascii=False)
