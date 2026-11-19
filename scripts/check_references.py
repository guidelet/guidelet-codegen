"""One-off validation and coverage statistics for exported references JSONL files."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from codegen.retrieval import JsonlReferenceSource, RetrievalConfig, normalize_token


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
    """Validate a references JSONL file using only public ``JsonlReferenceSource`` APIs."""
    cfg = RetrievalConfig() if config is None else config
    source = JsonlReferenceSource(
        jsonl_path,
        language=target_language or "cpp17",
        config=cfg,
        manifest_path=manifest_path,
    )
    records = source.all_records()
    fields = source.manifest_fields()

    by_problem: dict[str, list[str]] = {}
    records_by_problem: dict[str, list[tuple[str, str | None]]] = {}
    language_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    for rec in records:
        by_problem.setdefault(rec.problem_id, []).append(rec.source_submission_id)
        records_by_problem.setdefault(rec.problem_id, []).append(
            (rec.language, rec.quality_tier)
        )
        language_counts[rec.language] += 1
        tier_counts[rec.quality_tier if rec.quality_tier is not None else "null"] += 1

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
            items = records_by_problem.get(pid, [])
            if allowed_langs is not None:
                items = [
                    item for item in items if normalize_token(item[0]) in allowed_langs
                ]
            count = len(items)
            if count >= 1:
                covered += 1
            per_problem_counter[count] += 1
            for _, tier in items:
                eval_tier_counter[tier if tier is not None else "null"] += 1
        eval_total = len(eval_problem_ids)
        eval_covered = covered
        eval_dist = dict(sorted(per_problem_counter.items()))
        eval_tiers = dict(sorted(eval_tier_counter.items()))

    return ReferenceFileStats(
        total_rows=int(fields["references_row_count"]),
        distinct_problems=len(by_problem),
        file_sha256=str(fields["references_sha256"]),
        manifest_verified=bool(fields["references_manifest_verified"]),
        language_counts=dict(sorted(language_counts.items())),
        tier_counts=dict(sorted(tier_counts.items())),
        eval_total_problems=eval_total,
        eval_covered_problems=eval_covered,
        eval_solutions_per_problem_dist=eval_dist,
        eval_tier_counts=eval_tiers,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate an exported references JSONL file and report coverage stats."
    )
    parser.add_argument("jsonl_path", type=Path, help="Path to references JSONL file")
    parser.add_argument(
        "--manifest", type=Path, default=None, help="Optional explicit manifest path"
    )
    parser.add_argument(
        "--selection-json",
        type=Path,
        default=None,
        help="Optional eval-codegen-v1 selection.json for coverage statistics",
    )
    parser.add_argument(
        "--language",
        default="cpp17",
        help="Target language key in RetrievalConfig.language_map (default: cpp17)",
    )
    parser.add_argument(
        "--allow-missing-manifest",
        action="store_true",
        help="Set require_manifest=False when inspecting files without a manifest",
    )
    args = parser.parse_args(argv)

    eval_ids: list[str] | None = None
    if args.selection_json is not None:
        payload = json.loads(args.selection_json.read_text(encoding="utf-8"))
        eval_ids = [item["id"] for item in payload["selection"]]

    config = RetrievalConfig(require_manifest=not args.allow_missing_manifest)
    stats = analyze_references_file(
        args.jsonl_path,
        eval_problem_ids=eval_ids,
        target_language=args.language if eval_ids is not None else None,
        config=config,
        manifest_path=args.manifest,
    )
    print(json.dumps(asdict(stats), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
