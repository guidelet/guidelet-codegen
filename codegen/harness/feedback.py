"""Feedback formatting strategies and registry for H1 repair loops (A4)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

from codegen.harness.config import HarnessConfigError
from codegen.judge.http_client import VERDICTS, CaseResult, JudgeResult, JudgeTest

ALL_HARNESS_VERDICTS: tuple[str, ...] = VERDICTS
REPAIRABLE_VERDICTS: tuple[str, ...] = tuple(v for v in VERDICTS if v != "AC")


def first_failing_case(judge_result: JudgeResult) -> CaseResult | None:
    """Return the first non-AC ``CaseResult`` in ``judge_result.results``."""
    for case in judge_result.results:
        if case.verdict != "AC":
            return case
    return None


def _format_counts(counts: Mapping[str, int], verdict: str | None) -> str:
    del verdict
    return ", ".join(f"{name}={counts.get(name, 0)}" for name in VERDICTS)


def _allocate_lengths(lengths: list[int], budget: int) -> list[int]:
    """Allocate up to ``budget`` characters fairly across ``lengths`` via water-filling."""
    if budget <= 0 or not lengths:
        return [0] * len(lengths)
    alloc = [0] * len(lengths)
    remaining = budget
    active = [idx for idx, length in enumerate(lengths) if length > 0]
    while active and remaining > 0:
        share = max(1, remaining // len(active))
        progressed = False
        next_active: list[int] = []
        for idx in active:
            if remaining == 0:
                next_active.append(idx)
                continue
            cap = lengths[idx] - alloc[idx]
            grant = min(cap, share, remaining)
            alloc[idx] += grant
            remaining -= grant
            if grant > 0:
                progressed = True
            if alloc[idx] < lengths[idx]:
                next_active.append(idx)
        active = next_active
        if not progressed:
            break
    return alloc


def _truncate_exact(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit >= 4:
        return text[: limit - 3] + "..."
    return text[:limit]


class FeedbackStrategy(Protocol):
    """Strategy interface for formatting judge feedback sent to the repair LLM."""

    mode: str

    def format_feedback(
        self,
        judge_result: JudgeResult,
        tests: Sequence[JudgeTest],
        *,
        max_chars: int,
    ) -> str:
        """Render judge feedback bounded by ``max_chars``."""
        ...


class VerdictOnlyFeedbackStrategy:
    """Format only overall verdict and per-verdict counts without any test contents."""

    mode: str = "verdict_only"

    def format_feedback(
        self,
        judge_result: JudgeResult,
        tests: Sequence[JudgeTest],
        *,
        max_chars: int,
    ) -> str:
        """Render verdict and counts; never inspect or emit test input/output."""
        if max_chars < 1:
            raise HarnessConfigError("max_chars must be >= 1")
        verdict = judge_result.verdict or "UNKNOWN"
        counts_text = _format_counts(judge_result.counts, verdict)
        text = f"Verdict: {verdict}\nCounts: {counts_text}"
        if verdict == "CE" and judge_result.compile_error:
            text = f"{text}\nCompile error:\n{judge_result.compile_error}"
            return _truncate_exact(text, max_chars)
        return text[:max_chars]


class FailingTestFeedbackStrategy:
    """Format verdict, counts, and the first failing test's input/expected/stdout."""

    mode: str = "failing_test"

    def format_feedback(
        self,
        judge_result: JudgeResult,
        tests: Sequence[JudgeTest],
        *,
        max_chars: int,
    ) -> str:
        """Render verdict plus first failing case details truncated to ``max_chars``."""
        if max_chars < 1:
            raise HarnessConfigError("max_chars must be >= 1")
        verdict = judge_result.verdict or "UNKNOWN"
        counts_text = _format_counts(judge_result.counts, verdict)
        if verdict == "CE" and judge_result.compile_error:
            text = (
                f"Verdict: {verdict}\nCounts: {counts_text}\n"
                f"Compile error:\n{judge_result.compile_error}"
            )
            return _truncate_exact(text, max_chars)
        failing = first_failing_case(judge_result)
        if failing is None:
            text = f"Verdict: {verdict}\nCounts: {counts_text}"
            return text[:max_chars]

        matched = next((test for test in tests if test.id == failing.id), None)
        sections: list[tuple[str, str]] = [
            ("Input", matched.input_text if matched is not None else ""),
            ("Expected", matched.expected_output if matched is not None else ""),
            ("Stdout", failing.stdout),
        ]
        if failing.stderr:
            sections.append(("Stderr", failing.stderr))

        header = (
            f"Verdict: {verdict} (failing_test_id={failing.id}, "
            f"case_verdict={failing.verdict})\n"
            f"Counts: {counts_text}\n"
            "First failing test:\n"
        )
        section_headers = "".join(f"{label}:\n\n" for label, _ in sections[:-1])
        last_label, _ = sections[-1]
        skeleton = f"{header}{section_headers}{last_label}:\n"
        if len(skeleton) >= max_chars:
            return skeleton[:max_chars]

        budget = max_chars - len(skeleton)
        raw_values = [value for _, value in sections]
        if sum(len(value) for value in raw_values) <= budget:
            chosen = raw_values
        else:
            alloc = _allocate_lengths([len(value) for value in raw_values], budget)
            chosen = [
                _truncate_exact(value, limit)
                for value, limit in zip(raw_values, alloc, strict=True)
            ]

        parts = [header]
        for index, ((label, _), value) in enumerate(zip(sections, chosen, strict=True)):
            suffix = "\n" if index + 1 < len(sections) else ""
            parts.append(f"{label}:\n{value}{suffix}")
        rendered = "".join(parts)
        if len(rendered) > max_chars:
            return rendered[:max_chars]
        return rendered


FEEDBACK_STRATEGY_REGISTRY: dict[str, FeedbackStrategy] = {
    "verdict_only": VerdictOnlyFeedbackStrategy(),
    "failing_test": FailingTestFeedbackStrategy(),
}


def register_feedback_strategy(
    strategy: FeedbackStrategy, *, overwrite: bool = False
) -> None:
    """Register a ``FeedbackStrategy`` under ``strategy.mode``."""
    mode = strategy.mode.strip()
    if not mode:
        raise HarnessConfigError("Feedback strategy mode must not be blank")
    if mode in FEEDBACK_STRATEGY_REGISTRY and not overwrite:
        raise HarnessConfigError(f"Feedback strategy {mode!r} is already registered")
    FEEDBACK_STRATEGY_REGISTRY[mode] = strategy


def resolve_feedback_strategy(mode: str | None) -> FeedbackStrategy:
    """Resolve a registered ``FeedbackStrategy`` without silent fallback."""
    if mode is None or not mode.strip():
        supported = ", ".join(sorted(FEEDBACK_STRATEGY_REGISTRY))
        raise HarnessConfigError(
            f"harness.feedback is required; expected one of: {supported}"
        )
    normalized = mode.strip()
    strategy = FEEDBACK_STRATEGY_REGISTRY.get(normalized)
    if strategy is None:
        supported = ", ".join(sorted(FEEDBACK_STRATEGY_REGISTRY))
        raise HarnessConfigError(
            f"Unsupported harness.feedback {mode!r}; expected one of: {supported}"
        )
    return strategy
