"""Offline tests for R1 reference retrieval (JsonlReferenceSource, templates, script)."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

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
    format_references_block,
    register_jsonl_provider,
)
from scripts.check_references import analyze_references_file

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

    # Stable tier sort: gold (file order: sub_003 then sub_001), silver, bronze.
    cpp_selection = source.select_references("9000/A", language="cpp17")
    assert [s.source_submission_id for s in cpp_selection.solutions] == [
        "sub_003",
        "sub_001",
        "sub_002",
        "sub_004",
    ]
    assert cpp_selection.reference_ids == (
        "synthetic:sub_003",
        "synthetic:sub_001",
        "synthetic:sub_002",
        "synthetic:sub_004",
    )
    assert cpp_selection.skipped_too_long == ()

    py_selection = source.select_references("9000/A", language="python3")
    assert [s.source_submission_id for s in py_selection.solutions] == ["sub_005"]

    manifest_fields = source.manifest_fields()
    assert manifest_fields["retrieval_provider"] == "jsonl"
    assert manifest_fields["references_row_count"] == 8
    assert manifest_fields["references_manifest_verified"] is True
    assert manifest_fields["references_manifest"] is not None
    assert manifest_fields["skipped_too_long_count"] == 0


def test_stable_tier_ranking_preserves_file_order_when_tier_null_reversed_ids(
    tmp_path: Path,
) -> None:
    # Fixture 9000/B has sub_012 before sub_011 (both null) and sub_013 (bronze).
    source = JsonlReferenceSource(
        SAMPLE_JSONL,
        config=RetrievalConfig(n=5, tier_order=("gold", "silver", "bronze")),
    )
    selection = source.select_references("9000/B", language="cpp17")
    assert [(s.quality_tier, s.source_submission_id) for s in selection.solutions] == [
        ("bronze", "sub_013"),
        (None, "sub_012"),
        (None, "sub_011"),
    ]

    # Standalone null-tier file with IDs strictly descending: file order MUST be preserved.
    jsonl_file = tmp_path / "null_order.jsonl"
    _write_jsonl(
        jsonl_file,
        [
            json.dumps(
                {
                    "problem_id": "9002/A",
                    "source": "HUMAN",
                    "source_submission_id": "sub_999",
                    "language": "CPP",
                    "code": "int main(){return 1;}",
                    "quality_tier": None,
                }
            ),
            json.dumps(
                {
                    "problem_id": "9002/A",
                    "source": "HUMAN",
                    "source_submission_id": "sub_100",
                    "language": "CPP",
                    "code": "int main(){return 2;}",
                    "quality_tier": None,
                }
            ),
            json.dumps(
                {
                    "problem_id": "9002/A",
                    "source": "LLM",
                    "source_submission_id": "sub_001",
                    "language": "CPP",
                    "code": "int main(){return 3;}",
                    "quality_tier": None,
                }
            ),
        ],
    )
    null_source = JsonlReferenceSource(
        jsonl_file,
        config=RetrievalConfig(n=3, require_manifest=False),
    )
    null_selection = null_source.select_references("9002/A", language="cpp17")
    assert [s.source_submission_id for s in null_selection.solutions] == [
        "sub_999",
        "sub_100",
        "sub_001",
    ]

    # Reversing tier_order in config changes tier priority while keeping file order on ties.
    reversed_source = JsonlReferenceSource(
        SAMPLE_JSONL,
        config=RetrievalConfig(n=4, tier_order=("bronze", "silver", "gold")),
    )
    rev_selection = reversed_source.select_references("9000/A", language="cpp17")
    assert [s.source_submission_id for s in rev_selection.solutions] == [
        "sub_004",
        "sub_002",
        "sub_003",
        "sub_001",
    ]


def test_require_manifest_default_true_stops_when_missing(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "no_manifest.jsonl"
    _write_jsonl(
        jsonl_file,
        [SAMPLE_JSONL.read_text(encoding="utf-8").splitlines()[0]],
    )

    default_source = JsonlReferenceSource(jsonl_file)
    assert default_source.config.require_manifest is True
    with pytest.raises(
        ManifestIntegrityError, match="Missing required reference manifest"
    ):
        default_source.validate_ready()

    relaxed_source = JsonlReferenceSource(
        jsonl_file,
        config=RetrievalConfig(require_manifest=False),
    )
    relaxed_source.validate_ready()
    assert relaxed_source.manifest_fields()["references_manifest_verified"] is False


def test_minimal_manifest_only_requires_sha256_and_row_count(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "minimal.jsonl"
    first_line = SAMPLE_JSONL.read_text(encoding="utf-8").splitlines()[0]
    digest = _write_jsonl(jsonl_file, [first_line])

    manifest_file = tmp_path / "minimal.manifest.json"
    manifest_file.write_text(
        json.dumps({"sha256": digest, "row_count": 1}),
        encoding="utf-8",
    )

    source = JsonlReferenceSource(jsonl_file)
    source.validate_ready()
    assert source.manifest_fields()["references_manifest_verified"] is True


def test_n_zero_returns_empty() -> None:
    source = JsonlReferenceSource(SAMPLE_JSONL, config=RetrievalConfig(n=0))
    selection = source.select_references("9000/A", language="cpp17")
    assert selection.solutions == ()
    assert selection.reference_ids == ()
    assert selection.skipped_too_long == ()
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
    assert selection.skipped_too_long == ()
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
                    "language": "CPP",
                    "quality_tier": None,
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
                    "language": "CPP",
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
                    "language": "CPP",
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

    source = JsonlReferenceSource(
        bad_file,
        config=RetrievalConfig(require_manifest=False),
    )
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
                "row_count": 999,
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        ),
        encoding="utf-8",
    )

    source = JsonlReferenceSource(jsonl_copy)
    with pytest.raises(ManifestIntegrityError, match="Row count mismatch"):
        source.validate_ready()


def test_oversized_solutions_are_skipped_whole_never_truncated(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "long_refs.jsonl"
    rows = [
        json.dumps(
            {
                "problem_id": "9001/A",
                "source": "synthetic",
                "source_submission_id": "sub_too_long",
                "language": "CPP",
                "code": "A" * 100,
                "quality_tier": None,
            }
        ),
        json.dumps(
            {
                "problem_id": "9001/A",
                "source": "synthetic",
                "source_submission_id": "sub_fit_1",
                "language": "CPP",
                "code": "B" * 60,
                "quality_tier": None,
            }
        ),
        json.dumps(
            {
                "problem_id": "9001/A",
                "source": "synthetic",
                "source_submission_id": "sub_exceed_total",
                "language": "CPP",
                "code": "C" * 50,
                "quality_tier": None,
            }
        ),
        json.dumps(
            {
                "problem_id": "9001/A",
                "source": "synthetic",
                "source_submission_id": "sub_fit_2",
                "language": "CPP",
                "code": "D" * 30,
                "quality_tier": None,
            }
        ),
    ]
    _write_jsonl(jsonl_file, rows)

    source = JsonlReferenceSource(
        jsonl_file,
        config=RetrievalConfig(
            n=2,
            max_chars_per_solution=70,
            max_total_chars=100,
            require_manifest=False,
        ),
    )
    sel = source.select_references("9001/A", language="cpp17")
    assert [s.source_submission_id for s in sel.solutions] == [
        "sub_fit_1",
        "sub_fit_2",
    ]
    assert [s.code for s in sel.solutions] == ["B" * 60, "D" * 30]
    assert sel.total_chars == 90
    assert sel.skipped_too_long == (
        "synthetic:sub_too_long",
        "synthetic:sub_exceed_total",
    )

    fields = source.manifest_fields()
    assert fields["skipped_too_long_count"] == 2
    assert fields["skipped_too_long"] == {
        "9001/A": ["synthetic:sub_too_long", "synthetic:sub_exceed_total"]
    }


def test_pydantic_retrieval_config_validation_and_unmapped_language() -> None:
    with pytest.raises(ValidationError):
        RetrievalConfig(n=-1)
    with pytest.raises(ValidationError):
        RetrievalConfig(max_chars_per_solution=0)
    with pytest.raises(ValidationError):
        RetrievalConfig(max_total_chars=0)
    with pytest.raises(ValidationError):
        RetrievalConfig.model_validate({"n": True})
    with pytest.raises(ValidationError):
        RetrievalConfig.model_validate({"unknown_key": 1})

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


def test_check_references_script_uses_public_api() -> None:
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
