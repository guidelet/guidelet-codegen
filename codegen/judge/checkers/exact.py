# Source: https://github.com/hauuto/CPTestcaseGenerator/blob/fd071785636d6f397404a85a0574a220cfebec72/testgen/checkers/exact.py
# Upstream commit: fd071785636d6f397404a85a0574a220cfebec72 (fd07178)
# Changes: provenance header; import paths only.
from dataclasses import dataclass
from typing import ClassVar

from testgen.checker import Checker, register_checker


@register_checker
@dataclass(frozen=True)
class ExactChecker(Checker):
    kind: ClassVar[str] = "EXACT"

    def accepts(self, actual: str, expected: str) -> bool:
        return actual.replace("\r\n", "\n").rstrip("\n") == expected.replace("\r\n", "\n").rstrip("\n")
