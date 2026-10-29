# Source: https://github.com/hauuto/CPTestcaseGenerator/blob/fd071785636d6f397404a85a0574a220cfebec72/testgen/checkers/token.py
# Upstream commit: fd071785636d6f397404a85a0574a220cfebec72 (fd07178)
# Changes: provenance header; import paths only.
from dataclasses import dataclass
from typing import ClassVar

from testgen.checker import Checker, register_checker


@register_checker
@dataclass(frozen=True)
class TokenChecker(Checker):
    kind: ClassVar[str] = "TOKEN"

    def accepts(self, actual: str, expected: str) -> bool:
        return actual.split() == expected.split()


@register_checker
@dataclass(frozen=True)
class CaseInsensitiveTokenChecker(Checker):
    kind: ClassVar[str] = "CASE_INSENSITIVE_TOKEN"

    def accepts(self, actual: str, expected: str) -> bool:
        return [value.casefold() for value in actual.split()] == [value.casefold() for value in expected.split()]
