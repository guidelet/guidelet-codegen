"""JSONL-backed ReferenceProvider implementation for R1 grounding."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from codegen.grounding import (
    GroundingConfigError,
    ReferenceSolution,
    register_reference_provider,
)
from codegen.retrieval.config import RetrievalConfig, normalize_token
from codegen.retrieval.models import (
    ManifestIntegrityError,
    ReferenceManifest,
    ReferenceRecord,
    ReferenceSchemaError,
    RetrievalError,
)

LOG = logging.getLogger(__name__)
PROVIDER_NAME = "jsonl"


@dataclass(frozen=True)
class _LoadedReferences:
    records: tuple[ReferenceRecord, ...]
    by_problem: dict[str, tuple[ReferenceRecord, ...]]
    total_rows: int
    file_sha256: str
    manifest: ReferenceManifest | None
    manifest_path: Path | None


def _discover_manifest_path(
    jsonl_path: Path,
    explicit_manifest_path: Path | None,
    *,
    require_manifest: bool,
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

    if require_manifest:
        raise ManifestIntegrityError(
            f"Missing required reference manifest for {jsonl_path}; "
            f"expected one of: {', '.join(str(p) for p in candidates)}"
        )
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
    """``ReferenceProvider`` backed by a validated JSONL file and manifest."""

    provider_id: str = PROVIDER_NAME

    def __init__(
        self,
        path: Path | str,
        *,
        language: str = "cpp17",
        limit: int | None = None,
        config: RetrievalConfig | None = None,
        manifest_path: Path | str | None = None,
    ) -> None:
        if limit is not None and (isinstance(limit, bool) or limit < 0):
            raise GroundingConfigError("references limit must be non-negative")
        cfg = RetrievalConfig() if config is None else config
        if limit is not None:
            cfg = cfg.model_copy(update={"n": limit})
        self._allowed_languages = cfg.allowed_languages_for(language)
        self.jsonl_path = Path(path)
        self.language = language
        self.config = cfg
        self._explicit_manifest_path = (
            Path(manifest_path) if manifest_path is not None else None
        )
        self._cached: _LoadedReferences | None = None
        self._skipped_too_long_by_problem: dict[str, tuple[str, ...]] = {}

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
            self.jsonl_path,
            self._explicit_manifest_path,
            require_manifest=self.config.require_manifest,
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

        records: list[ReferenceRecord] = []
        grouped: dict[str, list[ReferenceRecord]] = {}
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
            records.append(record)
            grouped.setdefault(record.problem_id, []).append(record)

        total_rows = len(records)
        if manifest is not None and total_rows != manifest.row_count:
            raise ManifestIntegrityError(
                f"Row count mismatch for {self.jsonl_path}: "
                f"manifest expects {manifest.row_count}, actual is {total_rows}"
            )

        self._cached = _LoadedReferences(
            records=tuple(records),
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

    def all_records(self) -> tuple[ReferenceRecord, ...]:
        """Return all validated records in original JSONL file order."""
        return self._load().records

    def references(self, problem_id: str, limit: int) -> list[ReferenceSolution]:
        """Return up to ``min(limit, config.n)`` whole reference solutions."""
        if isinstance(limit, bool) or limit < 0:
            raise GroundingConfigError("references limit must be non-negative")
        loaded = self._load()
        effective_limit = min(limit, self.config.n)
        if effective_limit == 0:
            return []

        candidates = [
            record
            for record in loaded.by_problem.get(problem_id, ())
            if normalize_token(record.language) in self._allowed_languages
        ]
        if not candidates:
            LOG.info(
                "No reference solutions found for problem_id=%s language=%s",
                problem_id,
                self.language,
            )
            return []

        # Stable sort by tier_rank only; ties preserve original JSONL file order.
        candidates.sort(key=lambda rec: self.config.tier_rank(rec.quality_tier))

        selected: list[ReferenceSolution] = []
        skipped_too_long: list[str] = []
        total_chars = 0

        for record in candidates:
            if len(selected) >= effective_limit:
                break
            code_len = len(record.code)
            ref_id = f"{record.source}:{record.source_submission_id}"
            if (
                code_len > self.config.max_chars_per_solution
                or total_chars + code_len > self.config.max_total_chars
            ):
                skipped_too_long.append(ref_id)
                continue
            selected.append(
                ReferenceSolution(
                    problem_id=record.problem_id,
                    source=record.source,
                    source_submission_id=record.source_submission_id,
                    language=record.language,
                    code=record.code,
                    quality_tier=record.quality_tier,
                )
            )
            total_chars += code_len

        if skipped_too_long:
            skipped_tuple = tuple(skipped_too_long)
            self._skipped_too_long_by_problem[problem_id] = skipped_tuple
            LOG.info(
                "Skipped %s oversized reference solution(s) for problem_id=%s: %s",
                len(skipped_tuple),
                problem_id,
                ", ".join(skipped_tuple),
            )

        return selected

    def manifest_fields(self) -> dict[str, Any]:
        """Return provenance fields describing the loaded reference source."""
        loaded = self._load()
        skipped_total = sum(
            len(ids) for ids in self._skipped_too_long_by_problem.values()
        )
        return {
            "retrieval_provider": self.provider_id,
            "retrieval_language": self.language,
            "references_file": self.jsonl_path.name,
            "references_sha256": loaded.file_sha256,
            "references_row_count": loaded.total_rows,
            "references_manifest_verified": loaded.manifest is not None,
            "references_manifest": (
                loaded.manifest.model_dump() if loaded.manifest is not None else None
            ),
            "retrieval_n": self.config.n,
            "retrieval_require_manifest": self.config.require_manifest,
            "retrieval_tier_order": list(self.config.tier_order),
            "retrieval_max_chars_per_solution": self.config.max_chars_per_solution,
            "retrieval_max_total_chars": self.config.max_total_chars,
            "skipped_too_long_count": skipped_total,
            "skipped_too_long": {
                pid: list(ids)
                for pid, ids in sorted(self._skipped_too_long_by_problem.items())
            },
        }


def build_jsonl_reference_source(
    *,
    path: Path | str,
    limit: int = 2,
    language: str = "cpp17",
    config: RetrievalConfig | None = None,
    manifest_path: Path | str | None = None,
) -> JsonlReferenceSource:
    """Factory matching ``codegen.grounding.resolve_reference_provider``."""
    return JsonlReferenceSource(
        path,
        language=language,
        limit=limit,
        config=config,
        manifest_path=manifest_path,
    )


def register_jsonl_provider(*, overwrite: bool = True) -> None:
    """Register ``jsonl`` into ``codegen.grounding.REFERENCE_PROVIDER_REGISTRY``."""
    register_reference_provider(
        PROVIDER_NAME,
        build_jsonl_reference_source,
        overwrite=overwrite,
    )
