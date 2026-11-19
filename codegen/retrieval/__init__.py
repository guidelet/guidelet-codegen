"""Reference solution retrieval package (R1)."""

from __future__ import annotations

from codegen.grounding import format_references_for_prompt
from codegen.retrieval.config import (
    DEFAULT_LANGUAGE_MAP,
    DEFAULT_TIER_ORDER,
    RetrievalConfig,
    normalize_token,
)
from codegen.retrieval.jsonl_source import (
    PROVIDER_NAME,
    JsonlReferenceSource,
    build_jsonl_reference_source,
    register_jsonl_provider,
)
from codegen.retrieval.models import (
    ManifestIntegrityError,
    ReferenceManifest,
    ReferenceRecord,
    ReferenceSchemaError,
    RetrievalConfigError,
    RetrievalError,
)

__all__ = [
    "DEFAULT_LANGUAGE_MAP",
    "DEFAULT_TIER_ORDER",
    "JsonlReferenceSource",
    "ManifestIntegrityError",
    "PROVIDER_NAME",
    "ReferenceManifest",
    "ReferenceRecord",
    "ReferenceSchemaError",
    "RetrievalConfig",
    "RetrievalConfigError",
    "RetrievalError",
    "build_jsonl_reference_source",
    "format_references_for_prompt",
    "normalize_token",
    "register_jsonl_provider",
]
