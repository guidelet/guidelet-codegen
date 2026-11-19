"""Schema verification and coverage statistics for exported references JSONL files."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from codegen.retrieval.config import RetrievalConfig, _normalize_token
from codegen.retrieval.jsonl_source import JsonlReferenceSource


@dataclass(frozen=True)
class ReferenceFileStats:
    """Summary statistics produced after validating a references JSONL file."""

    total_rows: int
    distinct_problems: int
    file_sha256: str
    manifest_verified: bool
    language_counts: dict[str, int]
    tier_counts: dict[str, int]
    eval_total_problems: int | None = None
    eval_covered_problems: int | None = None
    eval_solutions_per_problem_dist: dict[int, int] | None = None
    eval_tier_counts: dict[str, int] | None = None


def analyze_references_file(
    jsonl_path: Path | str,
    *,
    eval_problem_ids: Sequence[str] | None = None,
    target_language: str | None = None,
    config: RetrievalConfig | None = None,
    manifest_path: Path | str | None = None,
) -> ReferenceFileStats:
    """Validate a references JSONL file (+ optional manifest) and compute stats."""
    cfg = RetrievalConfig() if config is None else config
    source = JsonlReferenceSource(
        jsonl_path,
        config=cfg,
        manifest_path=manifest_path,
    )
    loaded = source._load()

    language_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    for records in loaded.by_problem.values():
        for rec in records:
            language_counts[rec.language] += 1
            tier_counts[
                rec.quality_tier if rec.quality_tier is not None else "null"
            ] += 1

    eval_total: int | None = None
    eval_covered: int | None = None
    eval_dist: dict[int, int] | None = None
    eval_tiers: dict[str, int] | None = None

    if eval_problem_ids is not None:
        allowed_langs = (
            cfg.allowed_languages_for(target_language)
            if target_language is not None
            else None
        )
        per_problem_counter: Counter[int] = Counter()
        eval_tier_counter: Counter[str] = Counter()
        covered = 0
        for pid in eval_problem_ids:
            records = loaded.by_problem.get(pid, ())
            if allowed_langs is not None:
                records = tuple(
                    r for r in records if _normalize_token(r.language) in allowed_langs
                )
            count = len(records)
            if count >= 1:
                covered += 1
            per_problem_counter[count] += 1
            for rec in records:
                eval_tier_counter[
                    rec.quality_tier if rec.quality_tier is not None else "null"
                ] += 1
        eval_total = len(eval_problem_ids)
        eval_covered = covered
        eval_dist = dict(sorted(per_problem_counter.items()))
        eval_tiers = dict(sorted(eval_tier_counter.items()))

    return ReferenceFileStats(
        total_rows=loaded.total_rows,
        distinct_problems=len(loaded.by_problem),
        file_sha256=loaded.file_sha256,
        manifest_verified=loaded.manifest is not None,
        language_counts=dict(sorted(language_counts.items())),
        tier_counts=dict(sorted(tier_counts.items())),
        eval_total_problems=eval_total,
        eval_covered_problems=eval_covered,
        eval_solutions_per_problem_dist=eval_dist,
        eval_tier_counts=eval_tiers,
    )
