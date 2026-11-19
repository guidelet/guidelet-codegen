"""Declarative configuration for reference retrieval (R1)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

DEFAULT_LANGUAGE_MAP: dict[str, tuple[str, ...]] = {
    "cpp17": (
        "cpp17",
        "cpp",
        "c++",
        "c++17",
        "gnu c++17",
        "gnu c++17 (64)",
        "g++17",
    ),
    "python3": (
        "python3",
        "python",
        "python 3",
        "py3",
        "pypy 3",
        "pypy3",
    ),
}

DEFAULT_TIER_ORDER: tuple[str, ...] = ("gold", "silver", "bronze")


def _normalize_token(value: str) -> str:
    return " ".join(value.strip().lower().split())


@dataclass(frozen=True)
class RetrievalConfig:
    """Configuration for ``JsonlReferenceSource`` (R1).

    Attributes:
        n: Maximum number of reference solutions per problem (``>= 0``).
        language_map: Declarative mapping from target language (e.g. ``cpp17``)
            to accepted language strings emitted by the data system.
        tier_order: Ordered quality tiers from highest priority to lowest.
            ``None`` is always ranked after all non-null tiers.
        max_chars_per_solution: Maximum character length kept per solution.
        max_total_chars: Maximum combined character length across all selected
            solutions for one prompt.
    """

    n: int = 2
    language_map: Mapping[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(DEFAULT_LANGUAGE_MAP)
    )
    tier_order: tuple[str, ...] = DEFAULT_TIER_ORDER
    max_chars_per_solution: int = 4000
    max_total_chars: int = 8000

    def __post_init__(self) -> None:
        from codegen.retrieval.models import RetrievalConfigError

        if isinstance(self.n, bool) or self.n < 0:
            raise RetrievalConfigError("retrieval.n must be an integer >= 0")
        if (
            isinstance(self.max_chars_per_solution, bool)
            or self.max_chars_per_solution <= 0
        ):
            raise RetrievalConfigError(
                "retrieval.max_chars_per_solution must be an integer > 0"
            )
        if isinstance(self.max_total_chars, bool) or self.max_total_chars <= 0:
            raise RetrievalConfigError(
                "retrieval.max_total_chars must be an integer > 0"
            )
        if not self.language_map:
            raise RetrievalConfigError("retrieval.language_map must not be empty")
        for target, aliases in self.language_map.items():
            if not target.strip() or not aliases:
                raise RetrievalConfigError(
                    f"Invalid language_map entry for target {target!r}"
                )
            if any(not alias.strip() for alias in aliases):
                raise RetrievalConfigError(
                    f"Blank language alias in language_map for target {target!r}"
                )
        if any(not tier.strip() for tier in self.tier_order):
            raise RetrievalConfigError("retrieval.tier_order must not contain blanks")

    def allowed_languages_for(self, target_language: str) -> frozenset[str]:
        """Return normalized accepted source languages for ``target_language``."""
        from codegen.retrieval.models import RetrievalConfigError

        normalized_target = _normalize_token(target_language)
        normalized_map = {
            _normalize_token(key): frozenset(_normalize_token(v) for v in values)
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
        normalized = _normalize_token(quality_tier)
        order_index = {
            _normalize_token(tier): idx for idx, tier in enumerate(self.tier_order)
        }
        if normalized in order_index:
            return (0, order_index[normalized], "")
        return (1, 0, normalized)
