"""Fixed concept export from guidelet-data-system, dated 29/10/2026."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from config.settings import REPO_ROOT

SCHEMA_VERSION = "pilot-concepts-v2"
LEVELS = {f"L{number}": number for number in range(1, 6)}


@dataclass(frozen=True)
class Concept:
    id: str
    nameVi: str
    level: str
    category: str

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "nameVi": self.nameVi,
            "level": self.level,
            "category": self.category,
        }


class CatalogSnapshot(TypedDict):
    source: str
    export_date: str
    file_sha256: dict[str, str]
    concept_count: int
    concepts: list[dict[str, str]]
    prerequisites: list[dict[str, str]]
    prerequisite_policy: str


@dataclass(frozen=True)
class ConceptCatalog:
    concepts: tuple[Concept, ...]
    prerequisites: tuple[tuple[str, str], ...]
    file_hashes: dict[str, str]

    @property
    def ids(self) -> list[str]:
        return [concept.id for concept in self.concepts]

    @property
    def levels(self) -> dict[str, str]:
        return {concept.id: concept.level for concept in self.concepts}

    def prompt_rows(self) -> list[dict[str, str]]:
        return [concept.to_dict() for concept in self.concepts]

    def snapshot(self) -> CatalogSnapshot:
        return {
            "source": "guidelet-data-system concept table",
            "export_date": "2026-10-29",
            "file_sha256": self.file_hashes,
            "concept_count": len(self.concepts),
            "concepts": self.prompt_rows(),
            "prerequisites": [
                {"conceptId": concept, "prerequisiteId": prerequisite}
                for concept, prerequisite in self.prerequisites
            ],
            "prerequisite_policy": "Provenance and reference only; do not expand requiredConcepts before Jaccard or level checks.",
        }


def load_catalog(directory: Path | None = None) -> ConceptCatalog:
    directory = directory or REPO_ROOT / "data"

    def read(name: str, headers: list[str]) -> list[dict[str, str]]:
        with (directory / name).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != headers:
                raise ValueError(f"Unexpected headers in {name}; expected {headers}")
            rows = list(reader)
        if any(
            set(row) != set(headers)
            or any(
                not isinstance(row[key], str) or not row[key].strip() for key in headers
            )
            for row in rows
        ):
            raise ValueError(f"Empty or malformed fields in {name}")
        return rows

    concepts = tuple(
        Concept(**row)
        for row in read("concepts.csv", ["id", "nameVi", "level", "category"])
    )
    ids = {concept.id for concept in concepts}
    if not concepts or len(ids) != len(concepts):
        raise ValueError("Concept IDs must be nonempty and unique")
    if any(concept.level not in LEVELS for concept in concepts):
        raise ValueError("Concept levels must be L1..L5")
    edges = tuple(
        (row["conceptId"], row["prerequisiteId"])
        for row in read("concept_prerequisites.csv", ["conceptId", "prerequisiteId"])
    )
    if len(set(edges)) != len(edges) or any(
        left not in ids or right not in ids for left, right in edges
    ):
        raise ValueError("Prerequisites contain duplicate edges or unknown concept IDs")
    dependencies: dict[str, list[str]] = {concept: [] for concept in ids}
    for concept, prerequisite in edges:
        dependencies[concept].append(prerequisite)
    visited, active = set(), set()

    def visit(concept: str) -> None:
        if concept in active:
            raise ValueError("Concept prerequisite graph contains a cycle")
        if concept in visited:
            return
        active.add(concept)
        for prerequisite in dependencies[concept]:
            visit(prerequisite)
        active.remove(concept)
        visited.add(concept)

    for concept in ids:
        visit(concept)
    hashes = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ("concepts.csv", "concept_prerequisites.csv")
    }
    return ConceptCatalog(concepts, edges, hashes)


# JSON Schema keywords contain heterogeneous nested values; keep their existing open shape.
def validate_schema_catalog(
    schemas: dict[str, dict[str, Any]], catalog: ConceptCatalog
) -> None:
    for name, schema in schemas.items():
        item = schema["items"] if name == "approach" else schema
        if item["properties"]["requiredConcepts"]["items"].get("enum") != catalog.ids:
            raise ValueError(
                f"{name} schema concept enum differs from the fixed CSV export"
            )
