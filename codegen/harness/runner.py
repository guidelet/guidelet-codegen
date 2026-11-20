"""Template Method repair loop and atomic checkpointing for H1 (A5, A7)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, cast

from pydantic import BaseModel, ConfigDict, Field

from codegen.harness.config import HarnessConfig, HarnessConfigError
from codegen.harness.feedback import (
    ALL_HARNESS_VERDICTS,
    REPAIRABLE_VERDICTS,
    FeedbackStrategy,
    first_failing_case,
)
from codegen.judge.http_client import (
    CaseResult,
    JudgeConfigError,
    JudgeError,
    JudgeResult,
    JudgeTest,
    Verdict,
    empty_counts,
)
from codegen.languages import CodeExtractionError, LanguageSpec
from codegen.llm.budget import BudgetStop
from codegen.llm.client import LLMFinishError, LLMResponseError, LLMTransportError
from codegen.provenance import LLMProvenance, format_revision

LOG = logging.getLogger(__name__)

REPAIR_TEMPLATES: dict[str, tuple[str, str]] = {
    "python3": ("p3_repair", "p3_repair.txt"),
    "cpp17": ("p3_repair_cpp17", "p3_repair_cpp17.txt"),
}


class RepairLLM(Protocol):
    """Minimal LLM port required by ``RepairLoopTemplate``."""

    raw_output_dir: Path
    current_step: str

    def chat(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0,
        seed: int | None = None,
    ) -> str: ...


class RepairJudge(Protocol):
    """Minimal judge port required by ``RepairLoopTemplate``."""

    def evaluate(
        self,
        source: str,
        language: str,
        tests: Sequence[JudgeTest | Mapping[str, str]],
        time_limit_ms: int,
        memory_limit_mb: int,
    ) -> JudgeResult: ...


def sha256_text(text: str) -> str:
    """Return the UTF-8 SHA-256 hex digest of ``text``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def format_repair_prompt_version(template_name: str, content: str) -> str:
    """Format ``"<template_name>@<sha256[:12]>"`` for repair templates."""
    if not template_name.strip():
        raise HarnessConfigError("Repair template_name must not be empty")
    return f"{template_name}@{sha256_text(content)[:12]}"


def _utc_iso(current: datetime) -> str:
    if current.tzinfo is None or current.utcoffset() is None:
        raise HarnessConfigError("Injected clock must return a timezone-aware datetime")
    return current.astimezone(UTC).isoformat()


def _default_counts() -> dict[str, int]:
    return empty_counts()


class HarnessRoundRecord(BaseModel):
    """Schema for one round line in ``harness.jsonl``."""

    model_config = ConfigDict(extra="ignore")

    problem_id: str
    approach_id: str
    approach_index: int | None = None
    round: int
    code_valid: bool = True
    source: str | None = None
    verdict: str | None = None
    counts: dict[str, int] = Field(default_factory=_default_counts)
    failing_test_id: str | None = None
    source_sha256: str | None = None
    prompt_sha256: str
    model_id: str | None = None
    revision: str | None = None
    serving_mode: str | None = None
    prompt_version: str | None = None
    feedback_mode: str
    judged_at: str
    error: str | None = None

    def to_record(self) -> dict[str, object]:
        """Serialize this round record as a JSON-ready mapping."""
        return {
            "problem_id": self.problem_id,
            "approach_id": self.approach_id,
            "approach_index": self.approach_index,
            "round": self.round,
            "code_valid": self.code_valid,
            "source": self.source,
            "verdict": self.verdict,
            "counts": dict(self.counts),
            "failing_test_id": self.failing_test_id,
            "source_sha256": self.source_sha256,
            "prompt_sha256": self.prompt_sha256,
            "model_id": self.model_id,
            "revision": self.revision,
            "serving_mode": self.serving_mode,
            "prompt_version": self.prompt_version,
            "feedback_mode": self.feedback_mode,
            "judged_at": self.judged_at,
            "error": self.error,
        }


@dataclass(frozen=True)
class PairContext:
    """Inputs and round-0 P3 output for one ``(problem, approach)`` pair."""

    problem_id: str
    problem_text: str
    time_limit_ms: int
    memory_limit_mb: int
    tests: tuple[JudgeTest, ...]
    approach_id: str
    approach_index: int | None
    approach_json: str
    initial_code_valid: bool
    initial_source: str | None
    initial_source_sha256: str | None
    initial_prompt_sha256: str
    initial_model_id: str | None
    initial_revision: str | None
    initial_serving_mode: str | None
    initial_prompt_version: str | None


def select_winning_round(
    rounds: Sequence[HarnessRoundRecord],
) -> HarnessRoundRecord | None:
    """Pick the first AC round, else the last round with valid non-empty source."""
    for item in rounds:
        if (
            item.code_valid
            and item.verdict == "AC"
            and isinstance(item.source, str)
            and item.source.strip()
        ):
            return item
    for item in reversed(rounds):
        if (
            item.code_valid
            and item.error != "judge_input_invalid"
            and isinstance(item.source, str)
            and item.source.strip()
        ):
            return item
    for item in reversed(rounds):
        if item.code_valid and isinstance(item.source, str) and item.source.strip():
            return item
    return None


def _write_jsonl_atomic(path: Path, records: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def _read_harness_jsonl(path: Path) -> list[HarnessRoundRecord]:
    if not path.exists():
        return []
    records: list[HarnessRoundRecord] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError("Harness record must be a JSON object")
                records.append(HarnessRoundRecord.model_validate(payload))
            except Exception as error:
                raise HarnessConfigError(
                    f"Corrupt harness checkpoint {path.name}:{line_number}: {error}"
                ) from error
    return records


def _serialize_judge_result(result: JudgeResult) -> str:
    payload: dict[str, object] = {
        "verdict": result.verdict,
        "counts": dict(result.counts),
        "is_mock": result.is_mock,
        "results": [
            {
                "id": case.id,
                "verdict": case.verdict,
                "stdout": case.stdout,
                "stderr": case.stderr,
                "elapsed_ms": case.elapsed_ms,
            }
            for case in result.results
        ],
    }
    if result.compile_error is not None:
        payload["compile_error"] = result.compile_error
    return json.dumps(payload, ensure_ascii=False, allow_nan=False)


def _deserialize_judge_result(raw: str) -> JudgeResult:
    data = json.loads(raw)
    cases = [
        CaseResult(
            id=str(item["id"]),
            verdict=cast(Verdict, item["verdict"]),
            stdout=str(item.get("stdout", "")),
            stderr=str(item.get("stderr", "")),
            elapsed_ms=item.get("elapsed_ms"),
        )
        for item in data.get("results", [])
    ]
    raw_verdict = data.get("verdict")
    verdict = cast(Verdict | None, raw_verdict)
    counts = {str(k): int(v) for k, v in data.get("counts", {}).items()}
    return JudgeResult(
        verdict=verdict,
        counts=counts,
        results=cases,
        is_mock=bool(data.get("is_mock", False)),
        compile_error=data.get("compile_error"),
    )


class RepairLoopTemplate(ABC):
    """Template Method implementing the fixed H1 multi-round repair lifecycle (A5)."""

    def __init__(
        self,
        *,
        llm: RepairLLM,
        judge: RepairJudge,
        config: HarnessConfig,
        feedback_strategy: FeedbackStrategy,
        language_spec: LanguageSpec,
        repair_template_name: str,
        repair_template_content: str,
        model_id: str,
        serving_mode: str,
        clock: Callable[[], datetime],
        seed_fn: Callable[[str, str, int], int],
        system_prompt: str,
        temperature: float,
        error_formatter: Callable[[Exception], str],
        provenance_fn: Callable[[], LLMProvenance] | None = None,
    ) -> None:
        self._llm = llm
        self._judge = judge
        self.config = config
        self.feedback_strategy = feedback_strategy
        self.language_spec = language_spec
        self.repair_template_name = repair_template_name
        self.repair_template_content = repair_template_content
        self.repair_prompt_version = format_repair_prompt_version(
            repair_template_name, repair_template_content
        )
        self.model_id = model_id
        self.serving_mode = serving_mode
        self._clock = clock
        self._seed_fn = seed_fn
        self._system_prompt = system_prompt
        self._temperature = temperature
        self._error_formatter = error_formatter
        if provenance_fn is None:
            self._provenance_fn: Callable[[], LLMProvenance] = lambda: LLMProvenance(
                model_id=model_id,
                api_style="",
                provider="",
                serving_mode=serving_mode,
                revision=format_revision(model_id, clock()),
                quantization=None,
            )
        else:
            self._provenance_fn = provenance_fn
        self.judge_contract_version: str | None = None

    def run_pair(self, pair: PairContext) -> list[HarnessRoundRecord]:
        """Execute rounds ``0..K`` for one ``(problem, approach)`` pair."""
        if (
            not pair.initial_code_valid
            or not isinstance(pair.initial_source, str)
            or not pair.initial_source.strip()
        ):
            return []
        if not pair.tests:
            raise JudgeError(f"No tests available for problem {pair.problem_id!r}")

        rounds: list[HarnessRoundRecord] = []
        last_valid_source: str | None = None
        last_judge_result: JudgeResult | None = None

        for round_index in range(self.config.max_repair_rounds + 1):
            if round_index == 0:
                repair_prompt = ""
                expected_prompt_sha = pair.initial_prompt_sha256
            else:
                if last_judge_result is None or last_valid_source is None:
                    break
                feedback_text = self.feedback_strategy.format_feedback(
                    last_judge_result,
                    pair.tests,
                    max_chars=self.config.max_feedback_chars,
                )
                repair_prompt = self._render_repair_prompt(
                    pair, last_valid_source, feedback_text
                )
                expected_prompt_sha = sha256_text(repair_prompt)

            cached = self._get_cached_round(pair, round_index, expected_prompt_sha)
            if cached is not None:
                last_valid_source = cached.source
                last_judge_result = self._restore_judge_result(
                    pair, round_index, cached
                )
                rounds.append(cached)
                self._on_round_completed(
                    pair, cached, last_judge_result, from_cache=True
                )
                if self._should_stop_after_round(cached, round_index):
                    break
                continue

            if round_index == 0:
                current_source = pair.initial_source
                current_source_sha = pair.initial_source_sha256 or sha256_text(
                    current_source
                )
                model_id = pair.initial_model_id
                revision = pair.initial_revision
                serving_mode = pair.initial_serving_mode
                prompt_version = pair.initial_prompt_version
            else:
                prov = self._provenance_fn()
                model_id = prov.model_id
                revision = prov.revision
                serving_mode = prov.serving_mode
                prompt_version = self.repair_prompt_version
                try:
                    raw = self._invoke_repair_llm(pair, round_index, repair_prompt)
                    current_source = self.language_spec.extract_code(raw)
                except BudgetStop:
                    raise
                except Exception as error:
                    if not self._should_treat_llm_error_as_invalid_round(error):
                        raise
                    LOG.error(
                        "PH %s/%s round %d LLM/extract failed: %s",
                        pair.problem_id,
                        pair.approach_id,
                        round_index,
                        type(error).__name__,
                    )
                    failed_record = HarnessRoundRecord(
                        problem_id=pair.problem_id,
                        approach_id=pair.approach_id,
                        approach_index=pair.approach_index,
                        round=round_index,
                        code_valid=False,
                        source=None,
                        verdict=None,
                        counts=_default_counts(),
                        failing_test_id=None,
                        source_sha256=None,
                        prompt_sha256=expected_prompt_sha,
                        model_id=model_id,
                        revision=revision,
                        serving_mode=serving_mode,
                        prompt_version=prompt_version,
                        feedback_mode=self.config.feedback,
                        judged_at=_utc_iso(self._clock()),
                        error=self._error_formatter(error),
                    )
                    rounds.append(failed_record)
                    self._on_round_completed(
                        pair, failed_record, None, from_cache=False
                    )
                    break
                current_source_sha = sha256_text(current_source)

            try:
                judge_result = self._evaluate_candidate(pair, current_source)
            except ValueError as error:
                LOG.warning(
                    "PH %s/%s round %d judge input invalid: %s",
                    pair.problem_id,
                    pair.approach_id,
                    round_index,
                    self._error_formatter(error),
                )
                invalid_input_record = HarnessRoundRecord(
                    problem_id=pair.problem_id,
                    approach_id=pair.approach_id,
                    approach_index=pair.approach_index,
                    round=round_index,
                    code_valid=True,
                    source=current_source,
                    verdict=None,
                    counts=_default_counts(),
                    failing_test_id=None,
                    source_sha256=current_source_sha,
                    prompt_sha256=expected_prompt_sha,
                    model_id=model_id,
                    revision=revision,
                    serving_mode=serving_mode,
                    prompt_version=prompt_version,
                    feedback_mode=self.config.feedback,
                    judged_at=_utc_iso(self._clock()),
                    error="judge_input_invalid",
                )
                rounds.append(invalid_input_record)
                self._on_round_completed(
                    pair, invalid_input_record, None, from_cache=False
                )
                break
            except Exception as error:
                failed_judge_record = HarnessRoundRecord(
                    problem_id=pair.problem_id,
                    approach_id=pair.approach_id,
                    approach_index=pair.approach_index,
                    round=round_index,
                    code_valid=True,
                    source=current_source,
                    verdict=None,
                    counts=_default_counts(),
                    failing_test_id=None,
                    source_sha256=current_source_sha,
                    prompt_sha256=expected_prompt_sha,
                    model_id=model_id,
                    revision=revision,
                    serving_mode=serving_mode,
                    prompt_version=prompt_version,
                    feedback_mode=self.config.feedback,
                    judged_at=_utc_iso(self._clock()),
                    error=self._error_formatter(error),
                )
                self._on_judge_failure(pair, failed_judge_record, error)
                raise

            failing = first_failing_case(judge_result)
            record = HarnessRoundRecord(
                problem_id=pair.problem_id,
                approach_id=pair.approach_id,
                approach_index=pair.approach_index,
                round=round_index,
                code_valid=True,
                source=current_source,
                verdict=judge_result.verdict,
                counts=dict(judge_result.counts),
                failing_test_id=failing.id if failing is not None else None,
                source_sha256=current_source_sha,
                prompt_sha256=expected_prompt_sha,
                model_id=model_id,
                revision=revision,
                serving_mode=serving_mode,
                prompt_version=prompt_version,
                feedback_mode=self.config.feedback,
                judged_at=_utc_iso(self._clock()),
                error=None,
            )
            last_valid_source = current_source
            last_judge_result = judge_result
            rounds.append(record)
            self._on_round_completed(pair, record, judge_result, from_cache=False)
            if self._should_stop_after_round(record, round_index):
                break

        return rounds

    def _render_repair_prompt(
        self, pair: PairContext, previous_code: str, feedback_text: str
    ) -> str:
        text = self.repair_template_content
        replacements = {
            "PROBLEM": pair.problem_text,
            "APPROACH": pair.approach_json,
            "CODE": previous_code,
            "FEEDBACK": feedback_text,
        }
        for key, value in replacements.items():
            text = text.replace("$" + key, value)
        return text

    def _evaluate_candidate(self, pair: PairContext, source: str) -> JudgeResult:
        result = self._judge.evaluate(
            source,
            self.language_spec.judge_runtime,
            pair.tests,
            pair.time_limit_ms,
            pair.memory_limit_mb,
        )
        if result.contract_version is not None:
            self.judge_contract_version = result.contract_version
        if result.is_mock or result.verdict not in ALL_HARNESS_VERDICTS:
            raise JudgeError(
                f"Judge returned unsupported or mock verdict {result.verdict!r} in H1 harness"
            )
        return result

    def _should_stop_after_round(
        self, record: HarnessRoundRecord, round_index: int
    ) -> bool:
        return (
            not record.code_valid
            or record.verdict == "AC"
            or round_index >= self.config.max_repair_rounds
        )

    def _invoke_repair_llm(
        self, pair: PairContext, round_index: int, prompt: str
    ) -> str:
        self._prepare_llm_for_round(pair, round_index)
        return self._llm.chat(
            prompt,
            self._system_prompt,
            self._temperature,
            self._seed_fn(pair.problem_id, pair.approach_id, round_index),
        )

    def _should_treat_llm_error_as_invalid_round(self, error: Exception) -> bool:
        if isinstance(
            error, (BudgetStop, JudgeError, JudgeConfigError, HarnessConfigError)
        ):
            return False
        return isinstance(
            error,
            (
                CodeExtractionError,
                LLMResponseError,
                LLMFinishError,
                LLMTransportError,
                ValueError,
            ),
        )

    @abstractmethod
    def _prepare_llm_for_round(self, pair: PairContext, round_index: int) -> None: ...

    @abstractmethod
    def _get_cached_round(
        self, pair: PairContext, round_index: int, expected_prompt_sha: str
    ) -> HarnessRoundRecord | None: ...

    @abstractmethod
    def _restore_judge_result(
        self, pair: PairContext, round_index: int, record: HarnessRoundRecord
    ) -> JudgeResult: ...

    @abstractmethod
    def _on_round_completed(
        self,
        pair: PairContext,
        record: HarnessRoundRecord,
        judge_result: JudgeResult | None,
        *,
        from_cache: bool,
    ) -> None: ...

    @abstractmethod
    def _on_judge_failure(
        self,
        pair: PairContext,
        record: HarnessRoundRecord,
        error: Exception,
    ) -> None: ...


class PilotHarnessRunner(RepairLoopTemplate):
    """Concrete ``RepairLoopTemplate`` persisting atomic ``harness.jsonl`` checkpoints."""

    def __init__(
        self,
        *,
        run_dir: Path,
        harness_filename: str = "harness.jsonl",
        llm: RepairLLM,
        judge: RepairJudge,
        config: HarnessConfig,
        feedback_strategy: FeedbackStrategy,
        language_spec: LanguageSpec,
        repair_template_name: str,
        repair_template_content: str,
        model_id: str,
        serving_mode: str,
        clock: Callable[[], datetime],
        seed_fn: Callable[[str, str, int], int],
        system_prompt: str,
        temperature: float,
        error_formatter: Callable[[Exception], str],
        provenance_fn: Callable[[], LLMProvenance] | None = None,
    ) -> None:
        super().__init__(
            llm=llm,
            judge=judge,
            config=config,
            feedback_strategy=feedback_strategy,
            language_spec=language_spec,
            repair_template_name=repair_template_name,
            repair_template_content=repair_template_content,
            model_id=model_id,
            serving_mode=serving_mode,
            clock=clock,
            seed_fn=seed_fn,
            system_prompt=system_prompt,
            temperature=temperature,
            error_formatter=error_formatter,
            provenance_fn=provenance_fn,
        )
        self.run_dir = run_dir
        self.harness_path = run_dir / harness_filename
        self._records_by_key: dict[tuple[str, str, int], HarnessRoundRecord] = {}
        self._load_existing_records()

    def _load_existing_records(self) -> None:
        existing = _read_harness_jsonl(self.harness_path)
        for item in existing:
            if item.feedback_mode != self.config.feedback:
                raise HarnessConfigError(
                    f"Existing {self.harness_path.name} uses feedback_mode="
                    f"{item.feedback_mode!r}, cannot resume with {self.config.feedback!r}; "
                    "use a NEW run-dir."
                )
            self._records_by_key[(item.problem_id, item.approach_id, item.round)] = item

    def _sidecar_path(
        self, problem_id: str, approach_id: str, round_index: int
    ) -> Path:
        label = re.sub(r"[^a-zA-Z0-9_-]", "_", problem_id)
        return (
            self.run_dir
            / "raw"
            / "PH"
            / label
            / approach_id
            / f"round_{round_index}.judge.json"
        )

    def _prepare_llm_for_round(self, pair: PairContext, round_index: int) -> None:
        label = re.sub(r"[^a-zA-Z0-9_-]", "_", pair.problem_id)
        self._llm.raw_output_dir = (
            self.run_dir
            / "raw"
            / "PH"
            / label
            / pair.approach_id
            / f"round_{round_index}"
        )
        self._llm.current_step = "PH"

    def _get_cached_round(
        self, pair: PairContext, round_index: int, expected_prompt_sha: str
    ) -> HarnessRoundRecord | None:
        key = (pair.problem_id, pair.approach_id, round_index)
        cached = self._records_by_key.get(key)
        if cached is None:
            return None
        if cached.feedback_mode != self.config.feedback:
            raise HarnessConfigError(
                f"Existing checkpoint for {key} uses feedback_mode="
                f"{cached.feedback_mode!r}, cannot resume with {self.config.feedback!r}"
            )
        if (
            cached.code_valid is True
            and cached.verdict in ALL_HARNESS_VERDICTS
            and cached.error is None
            and isinstance(cached.source, str)
            and bool(cached.source.strip())
            and cached.source_sha256 == sha256_text(cached.source)
            and cached.prompt_sha256 == expected_prompt_sha
            and (round_index != 0 or cached.source_sha256 == pair.initial_source_sha256)
        ):
            LOG.info(
                "Reused PH checkpoint for %s/%s round %d",
                pair.problem_id,
                pair.approach_id,
                round_index,
            )
            return cached
        return None

    def _restore_judge_result(
        self, pair: PairContext, round_index: int, record: HarnessRoundRecord
    ) -> JudgeResult:
        sidecar = self._sidecar_path(pair.problem_id, pair.approach_id, round_index)
        if sidecar.exists():
            return _deserialize_judge_result(sidecar.read_text(encoding="utf-8"))
        cases: list[CaseResult] = []
        if record.failing_test_id is not None and record.verdict in REPAIRABLE_VERDICTS:
            cases.append(
                CaseResult(
                    id=record.failing_test_id,
                    verdict=cast(Verdict, record.verdict),
                    stdout="",
                    stderr="",
                    elapsed_ms=None,
                )
            )
        return JudgeResult(
            verdict=cast(Verdict | None, record.verdict),
            counts=dict(record.counts),
            results=cases,
            is_mock=False,
        )

    def _checkpoint_round(self, record: HarnessRoundRecord) -> None:
        key = (record.problem_id, record.approach_id, record.round)
        self._records_by_key[key] = record
        _write_jsonl_atomic(
            self.harness_path,
            (item.to_record() for item in self._records_by_key.values()),
        )

    def _on_round_completed(
        self,
        pair: PairContext,
        record: HarnessRoundRecord,
        judge_result: JudgeResult | None,
        *,
        from_cache: bool,
    ) -> None:
        if from_cache:
            return
        if judge_result is not None:
            sidecar = self._sidecar_path(
                pair.problem_id, pair.approach_id, record.round
            )
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            sidecar.write_text(_serialize_judge_result(judge_result), encoding="utf-8")
        self._checkpoint_round(record)

    def _on_judge_failure(
        self,
        pair: PairContext,
        record: HarnessRoundRecord,
        error: Exception,
    ) -> None:
        LOG.error(
            "PH judge infrastructure failure on %s/%s round %d: %s",
            pair.problem_id,
            pair.approach_id,
            record.round,
            type(error).__name__,
        )
        self._checkpoint_round(record)

    def _should_treat_llm_error_as_invalid_round(self, error: Exception) -> bool:
        if isinstance(
            error, (BudgetStop, JudgeError, JudgeConfigError, HarnessConfigError)
        ):
            return False
        # In batch pilot runs, any per-pair repair LLM/extraction failure marks that
        # round code_valid=False without aborting other pairs or problems.
        return True

    def all_records(self) -> list[HarnessRoundRecord]:
        """Return all persisted/executed round records in insertion order."""
        return list(self._records_by_key.values())


class FacadeHarnessRunner(RepairLoopTemplate):
    """In-memory ``RepairLoopTemplate`` used by ``CodegenFacade``."""

    def __init__(
        self,
        *,
        llm: RepairLLM,
        judge: RepairJudge,
        config: HarnessConfig,
        feedback_strategy: FeedbackStrategy,
        language_spec: LanguageSpec,
        repair_template_name: str,
        repair_template_content: str,
        model_id: str,
        serving_mode: str,
        clock: Callable[[], datetime],
        seed_fn: Callable[[str, str, int], int],
        system_prompt: str,
        temperature: float,
        error_formatter: Callable[[Exception], str],
        provenance_fn: Callable[[], LLMProvenance] | None = None,
    ) -> None:
        super().__init__(
            llm=llm,
            judge=judge,
            config=config,
            feedback_strategy=feedback_strategy,
            language_spec=language_spec,
            repair_template_name=repair_template_name,
            repair_template_content=repair_template_content,
            model_id=model_id,
            serving_mode=serving_mode,
            clock=clock,
            seed_fn=seed_fn,
            system_prompt=system_prompt,
            temperature=temperature,
            error_formatter=error_formatter,
            provenance_fn=provenance_fn,
        )

    def _prepare_llm_for_round(self, pair: PairContext, round_index: int) -> None:
        self._llm.current_step = "PH"

    def _get_cached_round(
        self, pair: PairContext, round_index: int, expected_prompt_sha: str
    ) -> HarnessRoundRecord | None:
        return None

    def _restore_judge_result(
        self, pair: PairContext, round_index: int, record: HarnessRoundRecord
    ) -> JudgeResult:
        raise AssertionError("FacadeHarnessRunner does not cache rounds")

    def _on_round_completed(
        self,
        pair: PairContext,
        record: HarnessRoundRecord,
        judge_result: JudgeResult | None,
        *,
        from_cache: bool,
    ) -> None:
        return None

    def _on_judge_failure(
        self,
        pair: PairContext,
        record: HarnessRoundRecord,
        error: Exception,
    ) -> None:
        return None

    def _should_treat_llm_error_as_invalid_round(self, error: Exception) -> bool:
        if isinstance(
            error, (BudgetStop, JudgeError, JudgeConfigError, HarnessConfigError)
        ):
            return False
        # Transport/API availability failures surface as LLMUnavailable in Facade;
        # only extraction failures end the pair with code_valid=False.
        return isinstance(error, CodeExtractionError)
