"""Deterministic prompt formatting for retrieved reference solutions."""

from __future__ import annotations

from collections.abc import Sequence

from codegen.retrieval.models import ReferenceSolution


def format_references_block(solutions: Sequence[ReferenceSolution]) -> str:
    """Format selected reference solutions for ``$REFERENCES`` substitution."""
    if not solutions:
        return "(none)"
    blocks: list[str] = []
    for index, solution in enumerate(solutions, start=1):
        tier_label = (
            solution.quality_tier if solution.quality_tier is not None else "null"
        )
        trunc_label = " [TRUNCATED]" if solution.truncated else ""
        header = (
            f"### Reference {index} "
            f"(id={solution.reference_id}, language={solution.language}, "
            f"quality_tier={tier_label}){trunc_label}"
        )
        blocks.append(f"{header}\n```\n{solution.code}\n```")
    return "\n\n".join(blocks)
