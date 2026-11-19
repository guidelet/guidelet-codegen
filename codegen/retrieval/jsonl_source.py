"""JSONL-backed reference solution provider (R1)."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from codegen.retrieval.config import RetrievalConfig, _normalize_token
from codegen.retrieval.models import (
    ManifestIntegrityError,
    ReferenceManifest,
    ReferenceProvider,
    ReferenceRecord,
    ReferenceSchemaError,
    ReferenceSelection,
    ReferenceSolution,
    RetrievalError,
)

LOG = logging.getLogger(__name__)
PROVIDER_NAME = "jsonl"


@dataclass(frozen=True)
class _LoadedReferences:
    by_problem: dict[str, tuple[ReferenceRecord, ...]]
    total_rows: int
    file_sha256: str
    manifest: ReferenceManifest | None
    manifest_path: Path | None


def _discover_manifest_path(
    jsonl_path: Path, explicit_manifest_path: Path | None
) -> Path | None:
    if explicit_manifest_path is not None:
        if not explicit_manifest_path.is_file():
            raise ManifestIntegrityError(
                f"Configured reference manifest does not exist: {explicit_manifest_path}"
            )
        return explicit_manifest_path

    candidates = (
        jsonl_path.with_suffix(".manifest.json"),
        Path(f"{jsonl_path}.manifest.json"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _format_validation_error(error: ValidationError) -> str:
    parts: list[str] = []
    for item in error.errors():
        loc = ".".join(str(piece) for piece in item.get("loc", ()))
        msg = str(item.get("msg", "validation error"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def _load_manifest(manifest_path: Path) -> ReferenceManifest:
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ManifestIntegrityError(
            f"Failed to read reference manifest {manifest_path}: {error}"
        ) from error
    try:
        return ReferenceManifest.model_validate(payload)
    except ValidationError as error:
        raise ManifestIntegrityError(
            f"Invalid reference manifest {manifest_path}: "
            f"{_format_validation_error(error)}"
        ) from error


class JsonlReferenceSource:
    """ReferenceProvider backed by a validated JSONL file and optional manifest."""

    name: str = PROVIDER_NAME

    def __init__(
        self,
        jsonl_path: Path | str,
        config: RetrievalConfig | None = None,
        *,
        manifest_path: Path | str | None = None,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.config = RetrievalConfig() if config is None else config
        self._explicit_manifest_path = (
            Path(manifest_path) if manifest_path is not None else None
        )
        self._cached: _LoadedReferences | None = None

    def _load(self) -> _LoadedReferences:
        if self._cached is not None:
            return self._cached

        if not self.jsonl_path.is_file():
            raise RetrievalError(
                f"References JSONL file does not exist: {self.jsonl_path}"
            )

        raw_bytes = self.jsonl_path.read_bytes()
        file_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        manifest_path = _discover_manifest_path(
            self.jsonl_path, self._explicit_manifest_path
        )
        manifest: ReferenceManifest | None = None
        if manifest_path is not None:
            manifest = _load_manifest(manifest_path)
            if manifest.file is not None and manifest.file != self.jsonl_path.name:
                raise ManifestIntegrityError(
                    f"Manifest {manifest_path} targets {manifest.file!r}, "
                    f"not {self.jsonl_path.name!r}"
                )
            if file_sha256 != manifest.sha256:
                raise ManifestIntegrityError(
                    f"SHA-256 mismatch for {self.jsonl_path}: "
                    f"manifest expects {manifest.sha256}, actual is {file_sha256}"
                )

        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ReferenceSchemaError(
                self.jsonl_path, 1, f"File is not valid UTF-8: {error}"
            ) from error

        grouped: dict[str, list[ReferenceRecord]] = {}
        total_rows = 0
        for line_number, raw_line in enumerate(text.splitlines(), start=1):
            if not raw_line.strip():
                raise ReferenceSchemaError(
                    self.jsonl_path, line_number, "Empty or blank JSONL line"
                )
            try:
                parsed: Any = json.loads(raw_line)
            except json.JSONDecodeError as error:
                raise ReferenceSchemaError(
                    self.jsonl_path,
                    line_number,
                    f"Malformed JSON: {error.msg}",
                ) from error
            if not isinstance(parsed, dict):
                raise ReferenceSchemaError(
                    self.jsonl_path,
                    line_number,
                    f"Expected JSON object, got {type(parsed).__name__}",
                )
            try:
                record = ReferenceRecord.model_validate(parsed)
            except ValidationError as error:
                raise ReferenceSchemaError(
                    self.jsonl_path,
                    line_number,
                    _format_validation_error(error),
                ) from error
            grouped.setdefault(record.problem_id, []).append(record)
            total_rows += 1

        if manifest is not None and total_rows != manifest.row_count:
            raise ManifestIntegrityError(
                f"Row count mismatch for {self.jsonl_path}: "
                f"manifest expects {manifest.row_count}, actual is {total_rows}"
            )

        self._cached = _LoadedReferences(
            by_problem={pid: tuple(items) for pid, items in grouped.items()},
            total_rows=total_rows,
            file_sha256=file_sha256,
            manifest=manifest,
            manifest_path=manifest_path,
        )
        return self._cached

    def validate_ready(self) -> None:
        """Eagerly validate the manifest, SHA-256, and every JSONL record."""
        self._load()

    def select_references(
        self, problem_id: str, *, language: str
    ) -> ReferenceSelection:
        """Select up to ``config.n`` deterministic, bounded reference solutions."""
        allowed_languages = self.config.allowed_languages_for(language)
        loaded = self._load()

        if self.config.n == 0:
            return ReferenceSelection(
                problem_id=problem_id,
                language=language,
                solutions=(),
                reference_ids=(),
                truncated=False,
                total_chars=0,
            )

        candidates = [
            record
            for record in loaded.by_problem.get(problem_id, ())
            if _normalize_token(record.language) in allowed_languages
        ]
        if not candidates:
            LOG.info(
                "No reference solutions found for problem_id=%s language=%s",
                problem_id,
                language,
            )
            return ReferenceSelection(
                problem_id=problem_id,
                language=language,
                solutions=(),
                reference_ids=(),
                truncated=False,
                total_chars=0,
            )

        candidates.sort(
            key=lambda rec: (
                self.config.tier_rank(rec.quality_tier),
                rec.source_submission_id,
            )
        )
        chosen = candidates[: self.config.n]

        remaining = self.config.max_total_chars
        selected: list[ReferenceSolution] = []
        any_truncated = False
        total_chars = 0

        for record in chosen:
            if remaining <= 0:
                any_truncated = True
                break
            limit = min(self.config.max_chars_per_solution, remaining)
            original_len = len(record.code)
            if original_len > limit:
                code = record.code[:limit]
                sol_truncated = True
                any_truncated = True
            else:
                code = record.code
                sol_truncated = False
            selected.append(
                ReferenceSolution(
                    problem_id=record.problem_id,
                    source=record.source,
                    source_submission_id=record.source_submission_id,
                    language=record.language,
                    code=code,
                    quality_tier=record.quality_tier,
                    truncated=sol_truncated,
                    original_chars=original_len,
                )
            )
            total_chars += len(code)
            remaining -= len(code)

        solutions_tuple = tuple(selected)
        return ReferenceSelection(
            problem_id=problem_id,
            language=language,
            solutions=solutions_tuple,
            reference_ids=tuple(sol.reference_id for sol in solutions_tuple),
            truncated=any_truncated,
            total_chars=total_chars,
        )

    def get_references(
        self, problem_id: str, *, language: str
    ) -> list[ReferenceSolution]:
        """Return selected reference solutions as a list (``ReferenceProvider`` port)."""
        return list(self.select_references(problem_id, language=language).solutions)

    def manifest_fields(self) -> dict[str, Any]:
        """Return provenance fields describing the loaded reference source."""
        loaded = self._load()
        return {
            "retrieval_provider": self.name,
            "references_file": self.jsonl_path.name,
            "references_sha256": loaded.file_sha256,
            "references_row_count": loaded.total_rows,
            "references_manifest": (
                loaded.manifest.model_dump() if loaded.manifest is not None else None
            ),
            "retrieval_n": self.config.n,
            "retrieval_tier_order": list(self.config.tier_order),
            "retrieval_max_chars_per_solution": self.config.max_chars_per_solution,
            "retrieval_max_total_chars": self.config.max_total_chars,
        }


def build_jsonl_reference_source(
    jsonl_path: Path | str,
    config: RetrievalConfig | None = None,
    *,
    manifest_path: Path | str | None = None,
) -> JsonlReferenceSource:
    """Factory function for registering ``jsonl`` in a reference provider registry."""
    return JsonlReferenceSource(
        jsonl_path,
        config=config,
        manifest_path=manifest_path,
    )


def register_jsonl_provider(
    registry: MutableMapping[str, Callable[..., ReferenceProvider]],
    *,
    name: str = PROVIDER_NAME,
) -> None:
    """Register ``JsonlReferenceSource`` in ``registry`` under ``name`` (default ``jsonl``)."""
    registry[name] = build_jsonl_reference_source


REFERENCE_PROVIDER_REGISTRY: dict[str, Callable[..., ReferenceProvider]] = {}
register_jsonl_provider(REFERENCE_PROVIDER_REGISTRY)
