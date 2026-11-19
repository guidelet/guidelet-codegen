"""Declarative Pydantic configuration for reference retrieval (R1)."""

from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
)

from codegen.retrieval.models import RetrievalConfigError

DEFAULT_LANGUAGE_MAP: dict[str, tuple[str, ...]] = {
    "cpp17": (
        "CPP",
        "cpp17",
        "cpp",
        "c++",
        "c++17",
        "gnu c++17",
        "gnu c++17 (64)",
        "g++17",
    ),
    "python3": (
        "PYTHON",
        "python3",
        "python",
        "python 3",
        "py3",
        "pypy 3",
        "pypy3",
    ),
}

DEFAULT_TIER_ORDER: tuple[str, ...] = ("gold", "silver", "bronze")


def normalize_token(value: str) -> str:
    """Normalize language or tier tokens for case-insensitive matching."""
    return " ".join(value.strip().lower().split())


class RetrievalConfig(BaseModel):
    """Pydantic configuration for ``JsonlReferenceSource`` (R1).

    Attributes:
        n: Maximum number of reference solutions per problem (``>= 0``).
        language_map: Declarative mapping from target language (e.g. ``cpp17``)
            to accepted language values emitted by the data system.
        tier_order: Ordered quality tiers from highest priority to lowest.
            ``None`` is always ranked after all non-null tiers.
        max_chars_per_solution: Maximum character length allowed for a single
            solution; longer solutions are skipped whole (never cut mid-code).
        max_total_chars: Maximum combined character length across all selected
            whole solutions for one prompt.
        require_manifest: Require a verified sidecar or explicit manifest
            (defaults to ``True``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n: StrictInt = Field(default=2, ge=0)
    language_map: dict[str, tuple[str, ...]] = Field(
        default_factory=lambda: dict(DEFAULT_LANGUAGE_MAP)
    )
    tier_order: tuple[str, ...] = DEFAULT_TIER_ORDER
    max_chars_per_solution: StrictInt = Field(default=4000, gt=0)
    max_total_chars: StrictInt = Field(default=8000, gt=0)
    require_manifest: StrictBool = True

    @field_validator("language_map")
    @classmethod
    def _validate_language_map(
        cls, value: dict[str, tuple[str, ...]]
    ) -> dict[str, tuple[str, ...]]:
        if not value:
            raise ValueError("retrieval.language_map must not be empty")
        for target, aliases in value.items():
            if not target.strip() or not aliases:
                raise ValueError(f"Invalid language_map entry for target {target!r}")
            if any(not alias.strip() for alias in aliases):
                raise ValueError(
                    f"Blank language alias in language_map for target {target!r}"
                )
        return value

    @field_validator("tier_order")
    @classmethod
    def _validate_tier_order(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not tier.strip() for tier in value):
            raise ValueError("retrieval.tier_order must not contain blanks")
        return value

    def allowed_languages_for(self, target_language: str) -> frozenset[str]:
        """Return normalized accepted source languages for ``target_language``."""
        normalized_target = normalize_token(target_language)
        normalized_map = {
            normalize_token(key): frozenset(normalize_token(v) for v in values)
            for key, values in self.language_map.items()
        }
        allowed = normalized_map.get(normalized_target)
        if allowed is None:
            supported = ", ".join(sorted(normalized_map))
            raise RetrievalConfigError(
                f"Unsupported target language {target_language!r} for retrieval; "
                f"expected one of: {supported}"
            )
        return allowed

    def tier_rank(self, quality_tier: str | None) -> tuple[int, int, str]:
        """Return deterministic sort key for ``quality_tier`` (``None`` always last)."""
        if quality_tier is None:
            return (2, 0, "")
        normalized = normalize_token(quality_tier)
        order_index = {
            normalize_token(tier): idx for idx, tier in enumerate(self.tier_order)
        }
        if normalized in order_index:
            return (0, order_index[normalized], "")
        return (1, 0, normalized)
