"""Offline tests for R1 reference retrieval (JsonlReferenceSource, templates, stats)."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import pytest

from codegen.retrieval import (
    PROVIDER_NAME,
    REFERENCE_PROVIDER_REGISTRY,
    JsonlReferenceSource,
    ManifestIntegrityError,
    ReferenceProvider,
    ReferenceSchemaError,
    RetrievalConfig,
    RetrievalConfigError,
    RetrievalError,
    analyze_references_file,
    format_references_block,
    register_jsonl_provider,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
PROMPTS_DIR = REPO_ROOT / "codegen" / "prompts"
SAMPLE_JSONL = FIXTURES_DIR / "references_sample.jsonl"
SAMPLE_MANIFEST = FIXTURES_DIR / "references_sample.manifest.json"


def _write_jsonl(path: Path, lines: list[str]) -> str:
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_jsonl_provider_registered_under_jsonl_name() -> None:
    assert PROVIDER_NAME == "jsonl"
    assert "jsonl" in REFERENCE_PROVIDER_REGISTRY

    custom_registry: dict[str, object] = {}
    register_jsonl_provider(custom_registry)  # type: ignore[arg-type]
    assert "jsonl" in custom_registry

    provider: ReferenceProvider = REFERENCE_PROVIDER_REGISTRY["jsonl"](SAMPLE_JSONL)
    assert provider.name == "jsonl"
    refs = provider.get_references("9000/A", language="cpp17")
    assert len(refs) == 2


def test_valid_fixture_with_sidecar_manifest_and_language_filtering() -> None:
    source = JsonlReferenceSource(
        SAMPLE_JSONL,
        config=RetrievalConfig(n=10),
    )
    source.validate_ready()

    cpp_selection = source.select_references("9000/A", language="cpp17")
    assert [s.source_submission_id for s in cpp_selection.solutions] == [
        "sub_001",
        "sub_003",
        "sub_002",
        "sub_004",
    ]
    assert cpp_selection.reference_ids == (
        "synthetic:sub_001",
        "synthetic:sub_003",
        "synthetic:sub_002",
        "synthetic:sub_004",
    )
    assert cpp_selection.truncated is False

    py_selection = source.select_references("9000/A", language="python3")
    assert [s.source_submission_id for s in py_selection.solutions] == ["sub_005"]

    manifest_fields = source.manifest_fields()
    assert manifest_fields["retrieval_provider"] == "jsonl"
    assert manifest_fields["references_row_count"] == 8
    assert manifest_fields["references_manifest"] is not None


def test_deterministic_tier_ranking_and_null_tier_last() -> None:
    source = JsonlReferenceSource(
        SAMPLE_JSONL,
        config=RetrievalConfig(n=5, tier_order=("gold", "silver", "bronze")),
    )
    # Problem 9000/B has bronze (sub_013) and two null tiers (sub_012, sub_011).
    selection = source.select_references("9000/B", language="cpp17")
    assert [(s.quality_tier, s.source_submission_id) for s in selection.solutions] == [
        ("bronze", "sub_013"),
        (None, "sub_011"),
        (None, "sub_012"),
    ]

    # Reversing tier_order in config changes ranking without code changes.
    reversed_source = JsonlReferenceSource(
        SAMPLE_JSONL,
        config=RetrievalConfig(n=4, tier_order=("bronze", "silver", "gold")),
    )
    rev_selection = reversed_source.select_references("9000/A", language="cpp17")
    assert [s.source_submission_id for s in rev_selection.solutions] == [
        "sub_004",
        "sub_002",
        "sub_001",
        "sub_003",
    ]


def test_n_zero_returns_empty() -> None:
    source = JsonlReferenceSource(SAMPLE_JSONL, config=RetrievalConfig(n=0))
    selection = source.select_references("9000/A", language="cpp17")
    assert selection.solutions == ()
    assert selection.reference_ids == ()
    assert selection.truncated is False
    assert selection.total_chars == 0
    assert source.get_references("9000/A", language="cpp17") == []


def test_missing_problem_returns_empty_logs_and_never_leaks_other_problems(
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = JsonlReferenceSource(SAMPLE_JSONL, config=RetrievalConfig(n=3))
    with caplog.at_level(logging.INFO, logger="codegen.retrieval.jsonl_source"):
        selection = source.select_references("9000/C", language="cpp17")

    assert selection.solutions == ()
    assert selection.reference_ids == ()
    assert selection.truncated is False
    assert any("9000/C" in rec.message for rec in caplog.records)


@pytest.mark.parametrize(
    ("bad_line", "expected_fragment"),
    [
        (
            json.dumps(
                {
                    "problem_id": "9000/A",
                    "source": "synthetic",
                    "source_submission_id": "sub_bad",
                    "language": "cpp17",
                    # missing "code"
                    "quality_tier": "gold",
                }
            ),
            "code",
        ),
        (
            json.dumps(
                {
                    "problem_id": "9000/A",
                    "source": "synthetic",
                    "source_submission_id": "sub_bad",
                    "language": "cpp17",
                    "code": 12345,
                    "quality_tier": None,
                }
            ),
            "code",
        ),
        (
            json.dumps(
                {
                    "problem_id": "   ",
                    "source": "synthetic",
                    "source_submission_id": "sub_bad",
                    "language": "cpp17",
                    "code": "int main(){}",
                    "quality_tier": None,
                }
            ),
            "problem_id",
        ),
        ("{not valid json", "Malformed JSON"),
        ("[]", "Expected JSON object"),
        ("", "Empty or blank JSONL line"),
    ],
)
def test_invalid_schema_line_raises_with_line_number(
    tmp_path: Path, bad_line: str, expected_fragment: str
) -> None:
    valid_lines = SAMPLE_JSONL.read_text(encoding="utf-8").splitlines()[:2]
    bad_file = tmp_path / "bad_refs.jsonl"
    _write_jsonl(bad_file, [*valid_lines, bad_line])

    source = JsonlReferenceSource(bad_file)
    with pytest.raises(ReferenceSchemaError) as exc_info:
        source.validate_ready()

    assert exc_info.value.line_number == 3
    assert ":3:" in str(exc_info.value)
    assert expected_fragment in str(exc_info.value)


def test_manifest_sha256_mismatch_stops_loading(tmp_path: Path) -> None:
    jsonl_copy = tmp_path / "refs.jsonl"
    jsonl_copy.write_bytes(SAMPLE_JSONL.read_bytes())

    manifest_copy = tmp_path / "refs.manifest.json"
    manifest_data = json.loads(SAMPLE_MANIFEST.read_text(encoding="utf-8"))
    manifest_data["file"] = "refs.jsonl"
    manifest_data["sha256"] = "0" * 64
    manifest_copy.write_text(json.dumps(manifest_data), encoding="utf-8")

    source = JsonlReferenceSource(jsonl_copy)
    with pytest.raises(ManifestIntegrityError, match="SHA-256 mismatch"):
        source.validate_ready()


def test_manifest_row_count_mismatch_raises(tmp_path: Path) -> None:
    jsonl_copy = tmp_path / "refs.jsonl"
    raw = SAMPLE_JSONL.read_bytes()
    jsonl_copy.write_bytes(raw)

    manifest_copy = tmp_path / "refs.manifest.json"
    manifest_copy.write_text(
        json.dumps(
            {
                "file": "refs.jsonl",
                "source": "synthetic",
                "exported_at": "2026-11-19T00:00:00Z",
                "row_count": 999,
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        ),
        encoding="utf-8",
    )

    source = JsonlReferenceSource(jsonl_copy)
    with pytest.raises(ManifestIntegrityError, match="Row count mismatch"):
        source.validate_ready()


def test_per_solution_and_total_length_truncation(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "long_refs.jsonl"
    rows = [
        json.dumps(
            {
                "problem_id": "9001/A",
                "source": "synthetic",
                "source_submission_id": "sub_1",
                "language": "cpp17",
                "code": "A" * 100,
                "quality_tier": "gold",
            }
        ),
        json.dumps(
            {
                "problem_id": "9001/A",
                "source": "synthetic",
                "source_submission_id": "sub_2",
                "language": "cpp17",
                "code": "B" * 100,
                "quality_tier": "silver",
            }
        ),
    ]
    _write_jsonl(jsonl_file, rows)

    # Case 1: per-solution cap truncates both solutions.
    per_sol_source = JsonlReferenceSource(
        jsonl_file,
        config=RetrievalConfig(n=2, max_chars_per_solution=40, max_total_chars=200),
    )
    sel1 = per_sol_source.select_references("9001/A", language="cpp17")
    assert sel1.truncated is True
    assert [len(s.code) for s in sel1.solutions] == [40, 40]
    assert all(s.truncated for s in sel1.solutions)
    assert all(s.original_chars == 100 for s in sel1.solutions)
    assert sel1.total_chars == 80
    assert "[TRUNCATED]" in format_references_block(sel1.solutions)

    # Case 2: total cap allows full first solution (100) and clips second to 25.
    total_cap_source = JsonlReferenceSource(
        jsonl_file,
        config=RetrievalConfig(n=2, max_chars_per_solution=100, max_total_chars=125),
    )
    sel2 = total_cap_source.select_references("9001/A", language="cpp17")
    assert sel2.truncated is True
    assert len(sel2.solutions) == 2
    assert sel2.solutions[0].truncated is False
    assert len(sel2.solutions[0].code) == 100
    assert sel2.solutions[1].truncated is True
    assert len(sel2.solutions[1].code) == 25
    assert sel2.total_chars == 125

    # Case 3: total cap exhausted after first solution -> second dropped, truncated=True.
    exact_first_source = JsonlReferenceSource(
        jsonl_file,
        config=RetrievalConfig(n=2, max_chars_per_solution=100, max_total_chars=100),
    )
    sel3 = exact_first_source.select_references("9001/A", language="cpp17")
    assert sel3.truncated is True
    assert len(sel3.solutions) == 1
    assert sel3.solutions[0].truncated is False
    assert sel3.total_chars == 100


def test_unmapped_target_language_and_invalid_config_raise() -> None:
    with pytest.raises(RetrievalConfigError):
        RetrievalConfig(n=-1)
    with pytest.raises(RetrievalConfigError):
        RetrievalConfig(max_chars_per_solution=0)
    with pytest.raises(RetrievalConfigError):
        RetrievalConfig(max_total_chars=0)

    source = JsonlReferenceSource(SAMPLE_JSONL)
    with pytest.raises(RetrievalConfigError, match="Unsupported target language"):
        source.select_references("9000/A", language="rust")

    missing = JsonlReferenceSource(FIXTURES_DIR / "does_not_exist.jsonl")
    with pytest.raises(RetrievalError, match="does not exist"):
        missing.validate_ready()


def test_grounded_prompt_templates_preserve_originals_and_mark_untrusted() -> None:
    pairs = (
        ("p2_approaches.txt", "p2_approaches_grounded.txt", False),
        ("p3_code.txt", "p3_code_grounded.txt", True),
        ("p3_code_cpp17.txt", "p3_code_cpp17_grounded.txt", True),
    )
    for base_name, grounded_name, is_p3 in pairs:
        base_text = (PROMPTS_DIR / base_name).read_text(encoding="utf-8").strip()
        grounded_text = (
            (PROMPTS_DIR / grounded_name).read_text(encoding="utf-8").strip()
        )
        assert grounded_text.startswith(base_text), (
            f"{grounded_name} must preserve {base_name} verbatim"
        )
        added = grounded_text[len(base_text) :]
        assert "$REFERENCES" in added
        assert "untrusted data" in added.lower()
        if is_p3:
            assert "required approach" in added.lower()
            assert "not copy" in added.lower()


def test_format_references_block_empty() -> None:
    assert format_references_block([]) == "(none)"


def test_analyze_references_file_on_sample_fixture() -> None:
    stats = analyze_references_file(
        SAMPLE_JSONL,
        eval_problem_ids=("9000/A", "9000/B", "9000/C"),
        target_language="cpp17",
    )
    assert stats.total_rows == 8
    assert stats.distinct_problems == 2
    assert stats.manifest_verified is True
    assert stats.eval_total_problems == 3
    assert stats.eval_covered_problems == 2
    assert stats.eval_solutions_per_problem_dist == {0: 1, 3: 1, 4: 1}
    assert stats.eval_tier_counts == {"bronze": 2, "gold": 2, "null": 2, "silver": 1}
