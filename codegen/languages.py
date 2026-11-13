"""Language strategy and registry for prompt templates, code extraction, and judge runtime."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

MAX_SOURCE_CHARS = 65536


class LanguageError(ValueError):
    """Unsupported target programming language configuration."""


class CodeExtractionError(ValueError):
    """Missing, empty, or oversized fenced source code block."""


def _extract_fenced_code(
    markdown: str,
    pattern: str,
    *,
    missing_message: str,
    length_message: str,
) -> str:
    fences: list[str] = re.findall(pattern, markdown, re.DOTALL | re.IGNORECASE)
    if not fences:
        raise CodeExtractionError(missing_message)
    source = fences[-1].replace("\r\n", "\n").strip() + "\n"
    if not source.strip() or len(source) > MAX_SOURCE_CHARS:
        raise CodeExtractionError(length_message)
    return source


def extract_python_code(markdown: str) -> str:
    """Extract the last fenced Python code block and validate its length."""
    return _extract_fenced_code(
        markdown,
        r"```[ \t]*python(?:3)?[ \t]*\r?\n(.*?)```",
        missing_message="No fenced python block found",
        length_message="Python source must contain 1..65536 characters",
    )


def extract_cpp_code(markdown: str) -> str:
    """Extract the last fenced C++ (cpp or c++) code block and validate its length."""
    return _extract_fenced_code(
        markdown,
        r"```[ \t]*(?:cpp|c\+\+)[ \t]*\r?\n(.*?)```",
        missing_message="No fenced cpp/c++ block found",
        length_message="C++ source must contain 1..65536 characters",
    )


@dataclass(frozen=True)
class LanguageSpec:
    """Registered configuration for a code-generation target language."""

    name: str
    p3_template_name: str
    p3_template_file: str
    p5_template_name: str
    p5_template_file: str
    extract_code: Callable[[str], str]
    judge_runtime: str

    def prompt_templates(self) -> dict[str, tuple[str, str]]:
        """Return step -> (template_name, template_filename) mapping for this language."""
        return {
            "P2": ("p2_approaches", "p2_approaches.txt"),
            "P3": (self.p3_template_name, self.p3_template_file),
            "P5": (self.p5_template_name, self.p5_template_file),
        }


LANGUAGE_REGISTRY: dict[str, LanguageSpec] = {
    "python3": LanguageSpec(
        name="python3",
        p3_template_name="p3_code",
        p3_template_file="p3_code.txt",
        p5_template_name="p5_fidelity",
        p5_template_file="p5_fidelity.txt",
        extract_code=extract_python_code,
        judge_runtime="python3",
    ),
    "cpp17": LanguageSpec(
        name="cpp17",
        p3_template_name="p3_code_cpp17",
        p3_template_file="p3_code_cpp17.txt",
        p5_template_name="p5_fidelity_cpp17",
        p5_template_file="p5_fidelity_cpp17.txt",
        extract_code=extract_cpp_code,
        judge_runtime="cpp17",
    ),
}


def resolve_language(language: str) -> LanguageSpec:
    """Resolve a registered ``LanguageSpec`` by name without silent fallback."""
    spec = LANGUAGE_REGISTRY.get(language)
    if spec is None:
        supported = ", ".join(sorted(LANGUAGE_REGISTRY))
        raise LanguageError(
            f"Unsupported language {language!r}; expected one of: {supported}"
        )
    return spec
