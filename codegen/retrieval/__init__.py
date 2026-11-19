"""Reference solution retrieval package (R1)."""

from __future__ import annotations

from codegen.retrieval.config import (
    DEFAULT_LANGUAGE_MAP,
    DEFAULT_TIER_ORDER,
    RetrievalConfig,
    normalize_token,
)
from codegen.retrieval.formatting import format_references_block
from codegen.retrieval.jsonl_source import (
    PROVIDER_NAME,
    REFERENCE_PROVIDER_REGISTRY,
    JsonlReferenceSource,
    build_jsonl_reference_source,
    register_jsonl_provider,
)
from codegen.retrieval.models import (
    ManifestIntegrityError,
    ReferenceManifest,
    ReferenceProvider,
    ReferenceRecord,
    ReferenceSchemaError,
    ReferenceSelection,
    ReferenceSolution,
    RetrievalConfigError,
    RetrievalError,
)

__all__ = [
    "DEFAULT_LANGUAGE_MAP",
    "DEFAULT_TIER_ORDER",
    "JsonlReferenceSource",
    "ManifestIntegrityError",
    "PROVIDER_NAME",
    "REFERENCE_PROVIDER_REGISTRY",
    "ReferenceManifest",
    "ReferenceProvider",
    "ReferenceRecord",
    "ReferenceSchemaError",
    "ReferenceSelection",
    "ReferenceSolution",
    "RetrievalConfig",
    "RetrievalConfigError",
    "RetrievalError",
    "build_jsonl_reference_source",
    "format_references_block",
    "normalize_token",
    "register_jsonl_provider",
]
