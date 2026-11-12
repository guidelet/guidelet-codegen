"""Deterministic fidelity comparisons and explicitly denominated pilot metrics."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from typing import Any, Literal, TypedDict, cast

from codegen.concepts import LEVELS, SCHEMA_VERSION, ConceptCatalog, load_catalog


def normalize_complexity(value: str) -> str:
    value = value.replace("²", "^2").replace("³", "^3").replace("**", "^")
    value = unicodedata.normalize("NFKC", value).casefold()
    value = re.sub(r"\s+", "", value).replace("×", "*").replace("·", "*")
    if value.startswith("o(") and value.endswith(")"):
        value = value[2:-1]
    return value.replace("(", "").replace(")", "").replace("*", "")


def jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    """Compare exact concept-ID sets; no name aliases, case folding, or closure."""
    a, b = set(left), set(right)
    return len(a & b) / len(a | b) if a | b else 0.0


class ApproachShape(TypedDict):
    timeTypical: str
    requiredConcepts: list[str]


def distinct_approaches[T: ApproachShape](
    approaches: list[T], threshold: float = 0.8
) -> list[T]:
    """Stable greedy representatives; this heuristic does not prove semantic novelty."""
    representatives: list[T] = []
    for approach in approaches:
        if not any(
            normalize_complexity(approach["timeTypical"])
            == normalize_complexity(existing["timeTypical"])
            and jaccard(approach["requiredConcepts"], existing["requiredConcepts"])
            >= threshold
            for existing in representatives
        ):
            representatives.append(approach)
    return representatives


class RateResult(TypedDict):
    numerator: int
    denominator: int
    value: float | None


def rate(numerator: int, denominator: int) -> RateResult:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator else None,
    }


# Stage JSONL inputs include partial/error records with heterogeneous nested values.
type StageRecord = dict[str, Any]


class RecordIdentity(TypedDict):
    problem_id: object
    approach_id: object


class UnmappedEntry(TypedDict):
    name: str
    approach_count: int
    records: list[RecordIdentity]


type RateMetricKey = Literal[
    "json_valid_rate",
    "code_valid_rate",
    "judge_coverage",
    "ac_rate",
    "adjusted_correct_rate",
    "concept_match_rate",
    "complexity_match_rate",
    "fidelity_coverage",
    "level_consistent",
    "unmapped_rate",
    "ac_against_expectation_rate",
]


class MetricsResult(TypedDict):
    schema_version: str
    concept_vocabulary: dict[str, object]
    parameters: dict[str, object]
    json_valid_rate: RateResult
    code_valid_rate: RateResult
    judge_coverage: RateResult
    ac_rate: RateResult
    verdict_distribution: dict[str, RateResult]
    test_verdict_counts: dict[str, int]
    expected_tle: int
    adjusted_correct_rate: RateResult
    concept_match_rate: RateResult
    complexity_match_rate: RateResult
    fidelity_coverage: RateResult
    level_consistent: RateResult
    level_consistency: list[dict[str, object]]
    unmapped_rate: RateResult
    unmapped_concepts: list[UnmappedEntry]
    inferred_unmapped_concepts: list[UnmappedEntry]
    ac_against_expectation: list[dict[str, object]]
    ac_against_expectation_rate: RateResult
    errors: dict[str, int]
    mock_judge_records: int
    distinct_per_problem: dict[str, float | None]
    per_problem: list[dict[str, object]]
    limitations: list[str]


def compute_metrics(
    problems: list[StageRecord],
    approaches: list[StageRecord],
    codes: list[StageRecord],
    judged: list[StageRecord],
    fidelity: list[StageRecord],
    *,
    concept_threshold: float = 0.5,
    dedup_threshold: float = 0.8,
    catalog: ConceptCatalog | None = None,
) -> MetricsResult:
    catalog = catalog or load_catalog()
    valid = [
        row
        for row in approaches
        if row.get("json_valid") and isinstance(row.get("approach"), dict)
    ]
    lookup = {(row["problem_id"], row["approach_id"]): row["approach"] for row in valid}
    real = [
        row
        for row in judged
        if not row.get("is_mock")
        and row.get("verdict") in ("AC", "WA", "RE", "TLE")
        and not row.get("error")
    ]
    distribution = Counter(row["verdict"] for row in real)
    expected_tle = sum(
        row["verdict"] == "TLE"
        and lookup.get((row["problem_id"], row["approach_id"]), {}).get(
            "expectsFullPass"
        )
        is False
        for row in real
    )
    inferred = [row for row in fidelity if row.get("inference_valid")]
    by_fidelity = {
        (row.get("problem_id"), row.get("approach_id")): row for row in inferred
    }
    level_checks = []
    for row in valid:
        approach = row["approach"]
        ids = approach.get("requiredConcepts", [])
        unknown = sorted(set(ids) - catalog.levels.keys())
        required_rank = max(
            (
                LEVELS[catalog.levels[concept]]
                for concept in ids
                if concept in catalog.levels
            ),
            default=None,
        )
        consistent = (
            (LEVELS.get(approach.get("prerequisiteLevel"), 0) >= required_rank)
            if required_rank is not None and not unknown
            else None
        )
        level_checks.append(
            {
                "problem_id": row["problem_id"],
                "approach_id": row["approach_id"],
                "prerequisiteLevel": approach.get("prerequisiteLevel"),
                "required_level": f"L{required_rank}"
                if required_rank is not None
                else None,
                "level_consistent": consistent,
                "unknown_ids": unknown,
                "reason": "unknown IDs"
                if unknown
                else "no mapped IDs"
                if required_rank is None
                else None,
            }
        )
    evaluable_levels = [
        row for row in level_checks if row["level_consistent"] is not None
    ]

    def unmapped_names(rows: list[StageRecord], field: str) -> list[UnmappedEntry]:
        names: dict[str, list[RecordIdentity]] = {}
        for row in rows:
            for name in sorted(set((row.get(field) or {}).get("unmappedConcepts", []))):
                names.setdefault(name, []).append(
                    {"problem_id": row["problem_id"], "approach_id": row["approach_id"]}
                )
        return [
            {"name": name, "approach_count": len(occurrences), "records": occurrences}
            for name, occurrences in sorted(names.items())
        ]

    ac_against_expectation = []
    for row in real:
        key = (row["problem_id"], row["approach_id"])
        approach, observation = lookup.get(key, {}), by_fidelity.get(key, {})
        if row["verdict"] == "AC" and approach.get("expectsFullPass") is False:
            match = observation.get("concept_match")
            if observation.get("concept_jaccard") is not None:
                match = observation["concept_jaccard"] >= concept_threshold
            ac_against_expectation.append(
                {
                    "problem_id": key[0],
                    "approach_id": key[1],
                    "name": approach.get("name"),
                    "verdict": "AC",
                    "expectsFullPass": False,
                    "concept_match": match if observation else None,
                    "complexity_match": observation.get("complexity_match"),
                    "judged_at": row.get("judged_at"),
                    "note": "Suspected approach deviation; AC alone does not prove a deviation.",
                }
            )
    per_problem = []
    for problem in problems:
        if not problem.get("id"):
            continue
        pid = problem["id"]
        items = [row for row in valid if row["problem_id"] == pid]
        results = [row for row in real if row["problem_id"] == pid]
        per_problem.append(
            {
                "id": pid,
                "title": problem.get("title"),
                "valid_approaches": len(items),
                "distinct_approaches": len(
                    distinct_approaches(
                        [row["approach"] for row in items], dedup_threshold
                    )
                ),
                "judged": len(results),
                "ac": sum(row["verdict"] == "AC" for row in results),
                "official_tests_complete": problem.get("official_tests_complete"),
                "n_tests": problem.get("n_tests"),
            }
        )
    distinct = [row["distinct_approaches"] for row in per_problem]
    test_counts: Counter[str] = Counter()
    for row in real:
        test_counts.update(row.get("counts", {}))
    # All result fields and nested containers are constructed below with this shape.
    return cast(
        MetricsResult,
        {
            "schema_version": SCHEMA_VERSION,
            "concept_vocabulary": {
                "source": "guidelet-data-system",
                "export_date": "2026-10-29",
                "file_sha256": catalog.file_hashes,
            },
            "parameters": {
                "concept_threshold": concept_threshold,
                "dedup_threshold": dedup_threshold,
                "expectsFullPass": "model-proposed boolean; uncalibrated",
                "thresholds_calibrated": False,
            },
            "json_valid_rate": rate(len(valid), len(approaches)),
            "code_valid_rate": rate(
                sum(bool(row.get("code_valid")) for row in codes), len(codes)
            ),
            "judge_coverage": rate(len(real), len(valid)),
            "ac_rate": rate(distribution["AC"], len(real)),
            "verdict_distribution": {
                name: rate(distribution[name], len(real))
                for name in ("AC", "WA", "RE", "TLE")
            },
            "test_verdict_counts": {
                name: test_counts[name] for name in ("AC", "WA", "RE", "TLE")
            },
            "expected_tle": expected_tle,
            "adjusted_correct_rate": rate(distribution["AC"] + expected_tle, len(real)),
            "concept_match_rate": rate(
                sum(
                    row.get("concept_jaccard", 0) >= concept_threshold
                    for row in inferred
                ),
                len(inferred),
            ),
            "complexity_match_rate": rate(
                sum(bool(row.get("complexity_match")) for row in inferred),
                len(inferred),
            ),
            "fidelity_coverage": rate(
                len(inferred), sum(bool(row.get("code_valid")) for row in codes)
            ),
            "level_consistent": rate(
                sum(row["level_consistent"] for row in evaluable_levels),
                len(evaluable_levels),
            ),
            "level_consistency": level_checks,
            "unmapped_rate": rate(
                sum(bool(row["approach"].get("unmappedConcepts")) for row in valid),
                len(valid),
            ),
            "unmapped_concepts": unmapped_names(valid, "approach"),
            "inferred_unmapped_concepts": unmapped_names(inferred, "inferred"),
            "ac_against_expectation": ac_against_expectation,
            "ac_against_expectation_rate": rate(len(ac_against_expectation), len(real)),
            "errors": {
                "approach": len(approaches) - len(valid),
                "code": sum(not row.get("code_valid") for row in codes),
                "judge": sum(bool(row.get("error")) for row in judged),
                "fidelity": sum(not row.get("inference_valid") for row in fidelity),
            },
            "mock_judge_records": sum(bool(row.get("is_mock")) for row in judged),
            "distinct_per_problem": {
                "average": sum(distinct) / len(distinct) if distinct else None,
                "min": min(distinct) if distinct else None,
                "max": max(distinct) if distinct else None,
            },
            "per_problem": per_problem,
            "limitations": [
                "AC applies only to the available official_tests subset using TOKEN comparison.",
                "JSON validity uses planned approach records; transport failures count as failed attempts, not observed malformed JSON.",
                "Mock judgments and infrastructure errors are excluded from verdict denominators; see judge_coverage.",
                "Concept matching uses exact fixed IDs only; unmapped names and prerequisite closure are excluded from Jaccard.",
                "Level consistency is N/A when no mapped IDs exist; it uses the maximum direct catalog level, not prerequisite closure.",
                "AC against an expectsFullPass=false prediction is a review flag, not proof of approach deviation.",
                "Complexity normalization is heuristic; thresholds and expectsFullPass are uncalibrated.",
            ],
        },
    )


def render_report(
    metrics: MetricsResult,
    approaches: list[StageRecord],
    judged: list[StageRecord],
    fidelity: list[StageRecord],
) -> str:
    def formatted(value: RateResult) -> str:
        fraction = f"{value['numerator']}/{value['denominator']}"
        return fraction + (
            f" ({value['value']:.1%})" if value["value"] is not None else " (N/A)"
        )

    lines = [
        "# Pilot code generation report",
        "",
        "| Metric | Result |",
        "| --- | --- |",
    ]
    key: RateMetricKey | tuple[object, object]
    rate_keys: tuple[RateMetricKey, ...] = (
        "json_valid_rate",
        "code_valid_rate",
        "judge_coverage",
        "ac_rate",
        "adjusted_correct_rate",
        "concept_match_rate",
        "complexity_match_rate",
        "fidelity_coverage",
        "level_consistent",
        "unmapped_rate",
        "ac_against_expectation_rate",
    )
    for key in rate_keys:
        lines.append(f"| {key} | {formatted(metrics[key])} |")
    lines += [
        "",
        f"Expected TLE: {metrics['expected_tle']}; verdict distribution (per code):",
    ]
    lines += [
        f"- {name}: {formatted(value)}"
        for name, value in metrics["verdict_distribution"].items()
    ]
    lines += [
        "",
        f"Distinct approaches: {metrics['distinct_per_problem']}",
        f"Errors: {metrics['errors']}; mock judge records: {metrics['mock_judge_records']}",
        "",
        f"Parameters (proposed, uncalibrated): {metrics['parameters']}",
        "",
        "| Problem | Distinct/valid | AC/judged | Tests | Complete official suite? |",
        "| --- | --- | --- | --- | --- |",
    ]
    row: StageRecord | UnmappedEntry
    for row in metrics["per_problem"]:
        lines.append(
            f"| {row['id']} | {row['distinct_approaches']}/{row['valid_approaches']} | {row['ac']}/{row['judged']} | {row['n_tests']} | {row['official_tests_complete']} |"
        )
    lines += [
        "",
        "| Problem / approach | Name | timeTypical | expectsFullPass | Verdict | Concept / complexity match |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    by_judge = {(row.get("problem_id"), row.get("approach_id")): row for row in judged}
    by_fidelity = {
        (row.get("problem_id"), row.get("approach_id")): row for row in fidelity
    }

    def cell(value: object) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    for row in approaches:
        key = (row.get("problem_id"), row.get("approach_id"))
        approach = row.get("approach") or {}
        result, inferred = by_judge.get(key, {}), by_fidelity.get(key, {})
        verdict = (
            "MOCK"
            if result.get("is_mock")
            else result.get("verdict")
            or result.get("error")
            or row.get("parse_error")
            or "N/A"
        )
        fields = [
            f"{key[0]} / {key[1]}",
            approach.get("name", "N/A"),
            approach.get("timeTypical", "N/A"),
            approach.get("expectsFullPass", "N/A"),
            verdict,
            f"{inferred.get('concept_match', 'N/A')} / {inferred.get('complexity_match', 'N/A')}",
        ]
        lines.append("| " + " | ".join(cell(value) for value in fields) + " |")
    lines += [
        "",
        "## Level consistency",
        "",
        "| Problem / approach | Declared | Required max | Consistent |",
        "| --- | --- | --- | --- |",
    ]
    for row in metrics["level_consistency"]:
        lines.append(
            f"| {cell(row['problem_id'])} / {cell(row['approach_id'])} | {row['prerequisiteLevel']} | {row['required_level'] or 'N/A'} | {row['level_consistent'] if row['level_consistent'] is not None else 'N/A'} |"
        )
    lines += [
        "",
        "## Unmapped concepts — pending user review",
        "",
        "No catalog IDs are added automatically.",
        "",
        "| Origin | Name | Approaches | Records |",
        "| --- | --- | ---: | --- |",
    ]
    for origin, rows in (
        ("P2", metrics["unmapped_concepts"]),
        ("P5", metrics["inferred_unmapped_concepts"]),
    ):
        for row in rows:
            affected = ", ".join(
                f"{record['problem_id']}/{record['approach_id']}"
                for record in row["records"]
            )
            lines.append(
                f"| {origin} | {cell(row['name'])} | {row['approach_count']} | {cell(affected)} |"
            )
    lines += [
        "",
        "## AC against expectation — suspected approach deviation",
        "",
        "| Problem / approach | Name | concept_match | complexity_match |",
        "| --- | --- | --- | --- |",
    ]
    for row in metrics["ac_against_expectation"]:
        lines.append(
            f"| {cell(row['problem_id'])} / {cell(row['approach_id'])} | {cell(row['name'])} | {row['concept_match'] if row['concept_match'] is not None else 'N/A'} | {row['complexity_match'] if row['complexity_match'] is not None else 'N/A'} |"
        )
    lines += ["", "Limitations:", ""] + [f"- {item}" for item in metrics["limitations"]]
    return "\n".join(lines) + "\n"
