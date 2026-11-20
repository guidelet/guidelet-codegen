"""Problem source strategy and registry (open-r1 parquet vs fixed eval-snapshot)."""

from __future__ import annotations

import hashlib
import logging
import math
import random
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
)

from codegen.data import ProblemRecord, accepted_counts, iter_problems, official_tests
from codegen.judge.http_client import JudgeTest, normalize_newlines
from config.settings import REPO_ROOT

LOG = logging.getLogger(__name__)

DEFAULT_EVAL_SNAPSHOT_ID = "guidelet/eval-codegen-v1"
DEFAULT_EVAL_SNAPSHOT_REVISION = "c68defd4"
REQUIRED_SNAPSHOT_FILES: tuple[str, str] = ("problems.json", "selection.json")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ProblemSourceError(ValueError):
    """Base error for problem source configuration or loading failures."""


class ProblemSourceConfigError(ProblemSourceError):
    """Invalid CLI or option combination for the configured problem source."""


class EvalSnapshotError(ProblemSourceError):
    """Missing file, SHA-256 mismatch, schema error, or missing ID in eval-snapshot."""


def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("Boolean is not valid for numeric field")
    return value


def _require_nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("String value must not be blank")
    return value


class SnapshotFileEntryModel(BaseModel):
    """Manifest entry describing one verified file inside an eval snapshot."""

    model_config = ConfigDict(extra="ignore")

    file: str = Field(min_length=1)
    sha256: str
    size: int | None = None

    @field_validator("file")
    @classmethod
    def _validate_file(cls, value: str) -> str:
        return _require_nonblank(value)

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not _SHA256_RE.fullmatch(normalized):
            raise ValueError("sha256 must be a 64-character hexadecimal string")
        return normalized


class SnapshotManifestModel(BaseModel):
    """Pydantic boundary model for snapshot ``manifest.json``."""

    model_config = ConfigDict(extra="ignore")

    files: list[SnapshotFileEntryModel] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    sha256: str | None = None


class SnapshotSelectionEntryModel(BaseModel):
    """Single selected problem entry in snapshot ``selection.json``."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1)

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        return _require_nonblank(value)


class SnapshotSelectionModel(BaseModel):
    """Pydantic boundary model for snapshot ``selection.json``."""

    model_config = ConfigDict(extra="ignore")

    selection: list[SnapshotSelectionEntryModel] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SnapshotTestModel(BaseModel):
    """Single official test case in snapshot ``problems.json``."""

    model_config = ConfigDict(extra="ignore")

    input: str
    output: str


class SnapshotProblemModel(BaseModel):
    """Pydantic boundary model for one problem object in snapshot ``problems.json``."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1)
    rating: int
    statement: str = Field(min_length=1)
    time_limit: float
    memory_limit: float
    tests: list[SnapshotTestModel] = Field(min_length=1)
    contest_id: str | int | None = None
    contest_start: int | None = None
    title: str | None = None
    official_tests_complete: bool | None = None
    testset_size: int | None = None

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        return _require_nonblank(value)

    @field_validator("rating", mode="before")
    @classmethod
    def _validate_rating(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator("time_limit", "memory_limit", mode="before")
    @classmethod
    def _validate_numeric_limit_input(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator("time_limit", "memory_limit")
    @classmethod
    def _validate_positive_finite(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Limit must be finite and positive")
        return value


_PROBLEMS_ADAPTER: TypeAdapter[list[SnapshotProblemModel]] = TypeAdapter(
    list[SnapshotProblemModel]
)


@dataclass(frozen=True)
class SelectionOutcome:
    """Result of problem selection from a ``ProblemSource`` strategy."""

    problems: list[ProblemRecord]
    selection_manifest: dict[str, Any]
    ignored_options: tuple[str, ...] = ()


class ProblemSourceOptions(Protocol):
    """Configuration surface needed by ``resolve_problem_source``."""

    @property
    def problem_source(self) -> str: ...

    @property
    def eval_snapshot_dir(self) -> str | None: ...

    @property
    def eval_snapshot_revision(self) -> str: ...

    @property
    def problem_ids(self) -> tuple[str, ...]: ...

    @property
    def include_problem_ids(self) -> tuple[str, ...]: ...


class ProblemSource(Protocol):
    """Strategy interface for loading problems and test suites."""

    name: str

    def validate_ready(self) -> None: ...

    def select_problems(
        self,
        *,
        problems: int,
        seed: int,
        problem_ids: tuple[str, ...],
        include_problem_ids: tuple[str, ...],
        require_complete_tests: bool,
    ) -> SelectionOutcome: ...

    def load_tests(self, problem_ids: list[str]) -> dict[str, list[JudgeTest]]: ...

    def manifest_fields(self) -> dict[str, Any]: ...


class OpenR1ProblemSource:
    """Default problem source backed by local Open-R1 Parquet shards."""

    name = "openr1"

    def __init__(
        self,
        data_root: Path,
        *,
        accepted_counts_fn: Callable[[Path], dict[str, int]] = accepted_counts,
        iter_problems_fn: Callable[[Path], Iterator[ProblemRecord]] = iter_problems,
        official_tests_fn: Callable[
            [Path, list[str]], dict[str, list[JudgeTest]]
        ] = official_tests,
    ) -> None:
        self.data_root = data_root
        self._accepted_counts = accepted_counts_fn
        self._iter_problems = iter_problems_fn
        self._official_tests = official_tests_fn

    def validate_ready(self) -> None:
        return None

    def select_problems(
        self,
        *,
        problems: int,
        seed: int,
        problem_ids: tuple[str, ...],
        include_problem_ids: tuple[str, ...],
        require_complete_tests: bool,
    ) -> SelectionOutcome:
        counts = self._accepted_counts(self.data_root)
        candidates = [
            row
            for row in self._iter_problems(self.data_root)
            if row["n_tests"] > 0
            and row["rating"] is not None
            and 800 <= row["rating"] <= 1600
            and row["has_constraint_evidence"]
            and not row["is_interactive"]
            and row["time_limit_ms"] is not None
            and row["memory_limit_mb"] is not None
            and (
                not require_complete_tests or row.get("official_tests_complete") is True
            )
        ]
        for row in candidates:
            row["accepted_submission_count"] = counts.get(row["id"], 0)
            row["priority_group"] = (
                "ac_ge_2" if row["accepted_submission_count"] >= 2 else "fallback"
            )
        if problem_ids:
            by_id = {row["id"]: row for row in candidates}
            missing = set(problem_ids) - by_id.keys()
            if missing:
                raise ValueError(
                    f"Requested IDs absent or ineligible: {sorted(missing)}"
                )
            selected = [by_id[pid] for pid in problem_ids]
        else:
            by_id = {row["id"]: row for row in candidates}
            missing = set(include_problem_ids) - by_id.keys()
            if missing:
                raise ValueError(
                    f"Required included IDs absent or ineligible: {sorted(missing)}"
                )
            included = [by_id[pid] for pid in include_problem_ids]
            if len(included) > problems:
                raise ValueError("Included IDs exceed --problems")
            remaining = [
                row for row in candidates if row["id"] not in include_problem_ids
            ]
            priority = [row for row in remaining if row["priority_group"] == "ac_ge_2"]
            fallback = [row for row in remaining if row["priority_group"] == "fallback"]
            rng = random.Random(seed)
            rng.shuffle(priority)
            rng.shuffle(fallback)
            selected = included + (priority + fallback)[: problems - len(included)]
        if len(selected) < problems and not problem_ids:
            LOG.warning("Only %s eligible problems available", len(selected))
        selection_manifest: dict[str, Any] = {
            "ids": [row["id"] for row in selected],
            "candidate_count": len(candidates),
            "criteria": "official_tests nonempty; rating 800..1600; input_format has digit/inequality; stdio; non-null limits",
            "constraints_source": "input_format verbatim; textual constraint evidence heuristic",
            "require_complete_tests": require_complete_tests,
            "included_ids": include_problem_ids,
            "priority": ">=2 distinct accepted submission IDs, any language",
            "seed": seed,
        }
        return SelectionOutcome(
            problems=selected, selection_manifest=selection_manifest
        )

    def load_tests(self, problem_ids: list[str]) -> dict[str, list[JudgeTest]]:
        return self._official_tests(self.data_root, problem_ids)

    def manifest_fields(self) -> dict[str, Any]:
        return {}


@dataclass(frozen=True)
class _LoadedSnapshot:
    records: list[ProblemRecord]
    tests_by_id: dict[str, list[JudgeTest]]
    file_hashes: dict[str, str]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class EvalSnapshotProblemSource:
    """Offline problem source reading a verified local eval-codegen-v1 snapshot."""

    name = "eval-snapshot"

    def __init__(
        self,
        snapshot_dir: Path,
        *,
        dataset_revision: str = DEFAULT_EVAL_SNAPSHOT_REVISION,
        dataset_id: str = DEFAULT_EVAL_SNAPSHOT_ID,
    ) -> None:
        self.snapshot_dir = snapshot_dir.resolve()
        self.dataset_revision = dataset_revision
        self.dataset_id = dataset_id
        self._cached: _LoadedSnapshot | None = None

    def _read_required_bytes(self, filename: str) -> bytes:
        path = self.snapshot_dir / filename
        if not path.is_file():
            raise EvalSnapshotError(
                f"Missing required snapshot file {filename!r} in {self.snapshot_dir}"
            )
        return path.read_bytes()

    def _load(self) -> _LoadedSnapshot:
        if self._cached is not None:
            return self._cached
        if not self.snapshot_dir.is_dir():
            raise EvalSnapshotError(
                f"Snapshot directory does not exist: {self.snapshot_dir}"
            )

        manifest_bytes = self._read_required_bytes("manifest.json")
        try:
            manifest_model = SnapshotManifestModel.model_validate_json(manifest_bytes)
        except ValidationError as error:
            raise EvalSnapshotError(
                f"Invalid snapshot manifest.json: {error}"
            ) from error

        expected_hashes: dict[str, str] = {}
        for entry in manifest_model.files:
            if entry.file in expected_hashes:
                raise EvalSnapshotError(
                    f"Duplicate file entry {entry.file!r} in snapshot manifest.json"
                )
            expected_hashes[entry.file] = entry.sha256

        missing_manifest_entries = [
            name for name in REQUIRED_SNAPSHOT_FILES if name not in expected_hashes
        ]
        if missing_manifest_entries:
            raise EvalSnapshotError(
                "Snapshot manifest.json missing file hash entries: "
                + ", ".join(missing_manifest_entries)
            )

        raw_files: dict[str, bytes] = {}
        file_hashes: dict[str, str] = {"manifest.json": _sha256_bytes(manifest_bytes)}
        for name in REQUIRED_SNAPSHOT_FILES:
            raw = self._read_required_bytes(name)
            actual = _sha256_bytes(raw)
            expected = expected_hashes[name]
            if actual != expected:
                raise EvalSnapshotError(
                    f"SHA-256 mismatch for snapshot file {name!r}: "
                    f"expected {expected}, got {actual}"
                )
            raw_files[name] = raw
            file_hashes[name] = actual

        try:
            selection_model = SnapshotSelectionModel.model_validate_json(
                raw_files["selection.json"]
            )
        except ValidationError as error:
            raise EvalSnapshotError(
                f"Invalid snapshot selection.json: {error}"
            ) from error

        selection_ids: list[str] = []
        seen_selection: set[str] = set()
        for item in selection_model.selection:
            if item.id in seen_selection:
                raise EvalSnapshotError(
                    f"Duplicate problem ID {item.id!r} in snapshot selection.json"
                )
            seen_selection.add(item.id)
            selection_ids.append(item.id)

        try:
            problem_models = _PROBLEMS_ADAPTER.validate_json(raw_files["problems.json"])
        except ValidationError as error:
            raise EvalSnapshotError(
                f"Invalid snapshot problems.json: {error}"
            ) from error

        problems_by_id: dict[str, SnapshotProblemModel] = {}
        for problem in problem_models:
            if problem.id in problems_by_id:
                raise EvalSnapshotError(
                    f"Duplicate problem ID {problem.id!r} in snapshot problems.json"
                )
            problems_by_id[problem.id] = problem

        missing_ids = [pid for pid in selection_ids if pid not in problems_by_id]
        if missing_ids:
            raise EvalSnapshotError(
                "Snapshot selection.json references missing problem ID(s): "
                + ", ".join(missing_ids)
            )

        manifest_complete = manifest_model.metadata.get("official_tests_complete")
        default_complete = (
            manifest_complete if isinstance(manifest_complete, bool) else None
        )

        records: list[ProblemRecord] = []
        tests_by_id: dict[str, list[JudgeTest]] = {}
        for pid in selection_ids:
            prob = problems_by_id[pid]
            statement = normalize_newlines(prob.statement)
            tests = [
                JudgeTest(
                    str(index),
                    normalize_newlines(test.input),
                    normalize_newlines(test.output),
                )
                for index, test in enumerate(prob.tests, 1)
            ]
            records.append(
                {
                    "id": prob.id,
                    "title": prob.title if prob.title is not None else "",
                    "rating": prob.rating,
                    "statement": statement,
                    "input_spec": "",
                    "output_spec": "",
                    "constraints": "",
                    "has_constraint_evidence": bool(re.search(r"\d|[≤≥<>]", statement)),
                    "time_limit_ms": round(prob.time_limit * 1000),
                    "memory_limit_mb": round(prob.memory_limit),
                    "n_tests": len(tests),
                    "official_tests_complete": (
                        prob.official_tests_complete
                        if prob.official_tests_complete is not None
                        else default_complete
                    ),
                    "testset_size": (
                        prob.testset_size
                        if prob.testset_size is not None
                        else len(tests)
                    ),
                    "is_interactive": False,
                }
            )
            tests_by_id[pid] = tests

        self._cached = _LoadedSnapshot(
            records=records,
            tests_by_id=tests_by_id,
            file_hashes=file_hashes,
        )
        return self._cached

    def validate_ready(self) -> None:
        self._load()

    def select_problems(
        self,
        *,
        problems: int,
        seed: int,
        problem_ids: tuple[str, ...],
        include_problem_ids: tuple[str, ...],
        require_complete_tests: bool,
    ) -> SelectionOutcome:
        if include_problem_ids:
            raise ProblemSourceConfigError(
                "--include-problem-ids cannot be combined with --problem-source eval-snapshot"
            )
        loaded = self._load()
        if problem_ids:
            seen: set[str] = set()
            duplicates: list[str] = []
            for pid in problem_ids:
                if pid in seen and pid not in duplicates:
                    duplicates.append(pid)
                seen.add(pid)
            if duplicates:
                raise ProblemSourceConfigError(
                    "Duplicate problem ID(s) in --problem-ids for eval-snapshot: "
                    + ", ".join(duplicates)
                )
            by_id = {row["id"]: row for row in loaded.records}
            missing = [pid for pid in problem_ids if pid not in by_id]
            if missing:
                raise ProblemSourceConfigError(
                    "Unknown problem ID(s) in --problem-ids for eval-snapshot: "
                    + ", ".join(missing)
                )
            selected = [by_id[pid] for pid in problem_ids]
            criteria = "explicit --problem-ids subset of eval-snapshot"
            LOG.info(
                "eval-snapshot selected %s/%s problems via explicit --problem-ids; "
                "--problems=%s and --seed=%s are ignored for problem selection",
                len(selected),
                len(loaded.records),
                problems,
                seed,
            )
        else:
            selected = list(loaded.records)
            criteria = (
                "fixed snapshot order from selection.json (no filtering or sampling)"
            )
            LOG.info(
                "eval-snapshot selected %s problems in fixed selection.json order; "
                "--problems=%s and --seed=%s are ignored for problem selection",
                len(selected),
                problems,
                seed,
            )
        selection_manifest: dict[str, Any] = {
            "problem_source": self.name,
            "dataset_id": self.dataset_id,
            "dataset_revision": self.dataset_revision,
            "ids": [row["id"] for row in selected],
            "problem_count": len(selected),
            "criteria": criteria,
            "ignored_for_selection": ["problems", "seed"],
            "ignored_options": {"problems": problems, "seed": seed},
        }
        return SelectionOutcome(
            problems=selected,
            selection_manifest=selection_manifest,
            ignored_options=("problems", "seed"),
        )

    def load_tests(self, problem_ids: list[str]) -> dict[str, list[JudgeTest]]:
        loaded = self._load()
        missing = [pid for pid in problem_ids if pid not in loaded.tests_by_id]
        if missing:
            raise EvalSnapshotError(
                "Requested test suite for problem ID(s) absent from snapshot: "
                + ", ".join(missing)
            )
        return {pid: loaded.tests_by_id[pid] for pid in problem_ids}

    def manifest_fields(self) -> dict[str, Any]:
        loaded = self._load()
        return {
            "dataset_id": self.dataset_id,
            "dataset_revision": self.dataset_revision,
            "dataset_files_sha256": dict(loaded.file_hashes),
            "dataset_problem_count": len(loaded.records),
        }


class ProblemSourceFactory(Protocol):
    """Factory signature for registered problem sources."""

    def __call__(
        self,
        options: ProblemSourceOptions,
        data_root: Path,
        *,
        accepted_counts_fn: Callable[[Path], dict[str, int]],
        iter_problems_fn: Callable[[Path], Iterator[ProblemRecord]],
        official_tests_fn: Callable[[Path, list[str]], dict[str, list[JudgeTest]]],
        base_dir: Path,
    ) -> ProblemSource: ...


def _build_openr1_source(
    options: ProblemSourceOptions,
    data_root: Path,
    *,
    accepted_counts_fn: Callable[[Path], dict[str, int]],
    iter_problems_fn: Callable[[Path], Iterator[ProblemRecord]],
    official_tests_fn: Callable[[Path, list[str]], dict[str, list[JudgeTest]]],
    base_dir: Path,
) -> ProblemSource:
    if options.eval_snapshot_dir is not None and options.eval_snapshot_dir.strip():
        raise ProblemSourceConfigError(
            "--eval-snapshot-dir cannot be used with --problem-source openr1"
        )
    return OpenR1ProblemSource(
        data_root,
        accepted_counts_fn=accepted_counts_fn,
        iter_problems_fn=iter_problems_fn,
        official_tests_fn=official_tests_fn,
    )


def _build_eval_snapshot_source(
    options: ProblemSourceOptions,
    data_root: Path,
    *,
    accepted_counts_fn: Callable[[Path], dict[str, int]],
    iter_problems_fn: Callable[[Path], Iterator[ProblemRecord]],
    official_tests_fn: Callable[[Path, list[str]], dict[str, list[JudgeTest]]],
    base_dir: Path,
) -> ProblemSource:
    if not options.eval_snapshot_dir or not options.eval_snapshot_dir.strip():
        raise ProblemSourceConfigError(
            "--eval-snapshot-dir is required when --problem-source is 'eval-snapshot'"
        )
    if not options.eval_snapshot_revision or not options.eval_snapshot_revision.strip():
        raise ProblemSourceConfigError("--eval-snapshot-revision must not be empty")
    if options.include_problem_ids:
        raise ProblemSourceConfigError(
            "--include-problem-ids cannot be combined with --problem-source eval-snapshot"
        )
    snapshot_path = (
        base_dir / Path(options.eval_snapshot_dir.strip()).expanduser()
    ).resolve()
    return EvalSnapshotProblemSource(
        snapshot_path,
        dataset_revision=options.eval_snapshot_revision.strip(),
    )


PROBLEM_SOURCE_REGISTRY: dict[str, ProblemSourceFactory] = {
    "openr1": _build_openr1_source,
    "eval-snapshot": _build_eval_snapshot_source,
}


def resolve_problem_source(
    options: ProblemSourceOptions,
    data_root: Path,
    *,
    accepted_counts_fn: Callable[[Path], dict[str, int]] = accepted_counts,
    iter_problems_fn: Callable[[Path], Iterator[ProblemRecord]] = iter_problems,
    official_tests_fn: Callable[
        [Path, list[str]], dict[str, list[JudgeTest]]
    ] = official_tests,
    base_dir: Path | None = None,
) -> ProblemSource:
    """Resolve and validate the configured ``ProblemSource`` strategy."""
    factory = PROBLEM_SOURCE_REGISTRY.get(options.problem_source)
    if factory is None:
        supported = ", ".join(sorted(PROBLEM_SOURCE_REGISTRY))
        raise ProblemSourceConfigError(
            f"Unsupported problem_source {options.problem_source!r}; "
            f"expected one of: {supported}"
        )
    return factory(
        options,
        data_root,
        accepted_counts_fn=accepted_counts_fn,
        iter_problems_fn=iter_problems_fn,
        official_tests_fn=official_tests_fn,
        base_dir=REPO_ROOT if base_dir is None else base_dir,
    )
