"""Offline tests for R1 reference retrieval (JsonlReferenceSource, templates, script)."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from codegen.grounding import (
    REFERENCE_PROVIDER_REGISTRY,
    GroundingConfigError,
    ReferenceProvider,
    ReferenceSolution,
    format_references_for_prompt,
    resolve_reference_provider,
)
from codegen.retrieval import (
    PROVIDER_NAME,
    JsonlReferenceSource,
    ManifestIntegrityError,
    ReferenceSchemaError,
    RetrievalConfig,
    RetrievalConfigError,
    RetrievalError,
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


@pytest.fixture()
def sample_jsonl(tmp_path: Path) -> Path:
    """Copy committed fixture with LF line endings so SHA-256 matches on Windows and Linux."""
    dest_jsonl = tmp_path / SAMPLE_JSONL.name
    dest_jsonl.write_bytes(SAMPLE_JSONL.read_bytes().replace(b"\r\n", b"\n"))
    dest_manifest = tmp_path / SAMPLE_MANIFEST.name
    dest_manifest.write_bytes(SAMPLE_MANIFEST.read_bytes().replace(b"\r\n", b"\n"))
    return dest_jsonl


@pytest.fixture()
def registered_jsonl_provider() -> Iterator[None]:
    previous = REFERENCE_PROVIDER_REGISTRY.get(PROVIDER_NAME)
    register_jsonl_provider(overwrite=True)
    try:
        yield
    finally:
        if previous is None:
            REFERENCE_PROVIDER_REGISTRY.pop(PROVIDER_NAME, None)
        else:
            REFERENCE_PROVIDER_REGISTRY[PROVIDER_NAME] = previous


def test_jsonl_provider_registers_into_grounding_registry_and_matches_port(
    registered_jsonl_provider: None,
    sample_jsonl: Path,
) -> None:
    assert PROVIDER_NAME == "jsonl"
    assert "jsonl" in REFERENCE_PROVIDER_REGISTRY

    provider = resolve_reference_provider(
        "jsonl",
        path=sample_jsonl,
        limit=2,
        language="cpp17",
    )
    assert isinstance(provider, ReferenceProvider)
    assert provider.provider_id == "jsonl"

    refs = provider.references("9000/A", 2)
    assert len(refs) == 2
    assert all(isinstance(item, ReferenceSolution) for item in refs)
    assert [item.source_submission_id for item in refs] == ["sub_003", "sub_001"]

    serialized = json.loads(format_references_for_prompt(refs))
    assert [item["source_submission_id"] for item in serialized] == [
        "sub_003",
        "sub_001",
    ]


def test_valid_fixture_with_sidecar_manifest_and_language_filtering(
    sample_jsonl: Path,
) -> None:
    cpp_source = JsonlReferenceSource(
        sample_jsonl,
        language="cpp17",
        limit=10,
    )
    cpp_source.validate_ready()

    # Stable tier sort: gold (file order: sub_003 then sub_001), silver, bronze.
    cpp_refs = cpp_source.references("9000/A", 10)
    assert [s.source_submission_id for s in cpp_refs] == [
        "sub_003",
        "sub_001",
        "sub_002",
        "sub_004",
    ]

    py_source = JsonlReferenceSource(
        sample_jsonl,
        language="python3",
        limit=10,
    )
    py_refs = py_source.references("9000/A", 10)
    assert [s.source_submission_id for s in py_refs] == ["sub_005"]

    manifest_fields = cpp_source.manifest_fields()
    assert manifest_fields["retrieval_provider"] == "jsonl"
    assert manifest_fields["retrieval_language"] == "cpp17"
    assert manifest_fields["references_row_count"] == 8
    assert manifest_fields["references_manifest_verified"] is True
    assert manifest_fields["references_manifest"] is not None
    assert manifest_fields["skipped_too_long_count"] == 0


def test_stable_tier_ranking_preserves_file_order_when_tier_null_reversed_ids(
    tmp_path: Path,
    sample_jsonl: Path,
) -> None:
    # Fixture 9000/B has sub_012 before sub_011 (both null) and sub_013 (bronze).
    source = JsonlReferenceSource(
        sample_jsonl,
        language="cpp17",
        config=RetrievalConfig(n=5, tier_order=("gold", "silver", "bronze")),
    )
    refs = source.references("9000/B", 5)
    assert [(s.quality_tier, s.source_submission_id) for s in refs] == [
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
        language="cpp17",
        config=RetrievalConfig(n=3, require_manifest=False),
    )
    null_refs = null_source.references("9002/A", 3)
    assert [s.source_submission_id for s in null_refs] == [
        "sub_999",
        "sub_100",
        "sub_001",
    ]

    # Reversing tier_order in config changes tier priority while keeping file order on ties.
    reversed_source = JsonlReferenceSource(
        sample_jsonl,
        language="cpp17",
        config=RetrievalConfig(n=4, tier_order=("bronze", "silver", "gold")),
    )
    rev_refs = reversed_source.references("9000/A", 4)
    assert [s.source_submission_id for s in rev_refs] == [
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

    default_source = JsonlReferenceSource(jsonl_file, language="cpp17")
    assert default_source.config.require_manifest is True
    with pytest.raises(
        ManifestIntegrityError, match="Missing required reference manifest"
    ):
        default_source.validate_ready()

    relaxed_source = JsonlReferenceSource(
        jsonl_file,
        language="cpp17",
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

    source = JsonlReferenceSource(jsonl_file, language="cpp17")
    source.validate_ready()
    assert source.manifest_fields()["references_manifest_verified"] is True


def test_n_zero_and_negative_limit_handling(sample_jsonl: Path) -> None:
    source = JsonlReferenceSource(sample_jsonl, language="cpp17", limit=0)
    assert source.references("9000/A", 5) == []

    source_nonzero = JsonlReferenceSource(sample_jsonl, language="cpp17", limit=5)
    assert source_nonzero.references("9000/A", 0) == []

    with pytest.raises(GroundingConfigError):
        source_nonzero.references("9000/A", -1)
    with pytest.raises(GroundingConfigError):
        JsonlReferenceSource(sample_jsonl, language="cpp17", limit=-1)


def test_missing_problem_returns_empty_logs_and_never_leaks_other_problems(
    caplog: pytest.LogCaptureFixture,
    sample_jsonl: Path,
) -> None:
    source = JsonlReferenceSource(sample_jsonl, language="cpp17", limit=3)
    with caplog.at_level(logging.INFO, logger="codegen.retrieval.jsonl_source"):
        refs = source.references("9000/C", 3)

    assert refs == []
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
        language="cpp17",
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

    source = JsonlReferenceSource(jsonl_copy, language="cpp17")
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

    source = JsonlReferenceSource(jsonl_copy, language="cpp17")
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
        language="cpp17",
        config=RetrievalConfig(
            n=2,
            max_chars_per_solution=70,
            max_total_chars=100,
            require_manifest=False,
        ),
    )
    refs = source.references("9001/A", 2)
    assert [s.source_submission_id for s in refs] == [
        "sub_fit_1",
        "sub_fit_2",
    ]
    assert [s.code for s in refs] == ["B" * 60, "D" * 30]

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

    with pytest.raises(RetrievalConfigError, match="Unsupported target language"):
        JsonlReferenceSource(SAMPLE_JSONL, language="rust")

    missing = JsonlReferenceSource(
        FIXTURES_DIR / "does_not_exist.jsonl", language="cpp17"
    )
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


def test_check_references_script_uses_public_api(sample_jsonl: Path) -> None:
    stats = analyze_references_file(
        sample_jsonl,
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
