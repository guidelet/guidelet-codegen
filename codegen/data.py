"""Adapter for the locally inspected Open-R1 Parquet schema (pilot-v1)."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import NotRequired, TypedDict

import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from codegen.judge.http_client import JudgeTest, normalize_newlines


class ProblemRecord(TypedDict):
    id: str
    title: str
    rating: int | None
    statement: str
    input_spec: str
    output_spec: str
    constraints: str
    has_constraint_evidence: bool
    time_limit_ms: int | None
    memory_limit_mb: int | None
    n_tests: int
    official_tests_complete: bool | None
    testset_size: int | None
    is_interactive: bool
    accepted_submission_count: NotRequired[int]
    priority_group: NotRequired[str]


def accepted_counts(root: Path, *, python_only: bool = False) -> dict[str, int]:
    submissions: dict[str, set[str]] = defaultdict(set)
    paths = sorted(
        (root / "codeforces-submissions/selected_accepted").glob("*.parquet")
    )
    if not paths:
        raise FileNotFoundError("No selected_accepted Parquet shards found")
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(
            columns=["submission_id", "problem_id", "programmingLanguage", "verdict"],
            batch_size=4096,
        ):
            for row in batch.to_pylist():
                language = (row["programmingLanguage"] or "").casefold()
                if row["verdict"] == "OK" and (
                    not python_only or "python" in language or "pypy" in language
                ):
                    submissions[row["problem_id"]].add(row["submission_id"])
    return {problem_id: len(ids) for problem_id, ids in submissions.items()}


def iter_problems(root: Path) -> Iterator[ProblemRecord]:
    paths = sorted((root / "codeforces/verifiable").glob("*.parquet"))
    if not paths:
        raise FileNotFoundError("No verifiable Parquet shards found")
    columns = [
        "id",
        "title",
        "rating",
        "description",
        "input_format",
        "output_format",
        "time_limit",
        "memory_limit",
        "official_tests",
        "official_tests_complete",
        "testset_size",
        "interaction_format",
        "input_mode",
    ]
    for path in paths:
        parquet = pq.ParquetFile(path)
        missing = set(columns) - set(parquet.schema_arrow.names)
        if missing:
            raise ValueError(
                f"Unexpected verifiable schema; missing columns: {sorted(missing)}"
            )
        for batch in parquet.iter_batches(columns=columns, batch_size=16):
            sizes = pc.list_value_length(batch.column("official_tests")).to_pylist()
            rows = batch.select(
                [name for name in columns if name != "official_tests"]
            ).to_pylist()
            for row, count in zip(rows, sizes, strict=False):
                input_spec = normalize_newlines(row["input_format"] or "")
                yield {
                    "id": row["id"],
                    "title": row["title"],
                    "rating": row["rating"],
                    "statement": normalize_newlines(row["description"] or ""),
                    "input_spec": input_spec,
                    "output_spec": normalize_newlines(row["output_format"] or ""),
                    # No constraints column exists: retain the actual input specification.
                    "constraints": input_spec,
                    "has_constraint_evidence": bool(
                        re.search(r"\d|[≤≥<>]", input_spec)
                    ),
                    "time_limit_ms": round(row["time_limit"] * 1000)
                    if row["time_limit"] is not None
                    else None,
                    "memory_limit_mb": round(row["memory_limit"])
                    if row["memory_limit"] is not None
                    else None,
                    "n_tests": count or 0,
                    "official_tests_complete": row["official_tests_complete"],
                    "testset_size": row["testset_size"],
                    "is_interactive": bool(row["interaction_format"])
                    or row["input_mode"] not in (None, "stdio"),
                }


def official_tests(root: Path, problem_ids: list[str]) -> dict[str, list[JudgeTest]]:
    if not problem_ids:
        return {}
    directory = root / "codeforces/verifiable"
    dataset = ds.dataset(
        [str(path) for path in sorted(directory.glob("*.parquet"))], format="parquet"
    )
    scanner = dataset.scanner(
        columns=["id", "official_tests"],
        filter=ds.field("id").isin(problem_ids),
        batch_size=8,
        use_threads=False,
    )
    result = {}
    for batch in scanner.to_batches():
        for row in batch.to_pylist():
            result[row["id"]] = [
                JudgeTest(
                    str(i),
                    normalize_newlines(test["input"]),
                    normalize_newlines(test["output"]),
                )
                for i, test in enumerate(row["official_tests"] or [], 1)
            ]
    return result
