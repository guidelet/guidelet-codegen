"""Concrete adapters for service ports."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import UTC, datetime

import httpx

from codegen.facade import (
    ApproachRequest,
    CodegenFacade,
    InvalidProblem,
    JudgeUnavailable,
    LLMUnavailable,
    ProblemTestCase,
    QuotaExhausted,
    StorageUnavailable,
)
from codegen.grounding import GroundingError
from codegen.harness import HarnessConfig, HarnessConfigError
from codegen.retrieval import RetrievalError
from codegen.service.ports import (
    GenerationOutcome,
    InvalidProblemError,
    JudgeUnavailableError,
    LLMUnavailableError,
    QuotaExhaustedError,
    ReferencesUnavailableError,
    StorageUnavailableError,
)
from codegen.service.schemas import (
    Approach,
    ApproachRequestBody,
    DependencyHealth,
    RoundVerdict,
)

log = logging.getLogger(__name__)


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


class HttpJudgeProbe:
    def __init__(self, url: str, timeout_s: float) -> None:
        self._url = url
        self._timeout_s = timeout_s

    def check(self) -> DependencyHealth:
        try:
            resp = httpx.get(self._url, timeout=self._timeout_s)
        except httpx.HTTPError as exc:
            return DependencyHealth(status="error", detail=type(exc).__name__)
        if resp.status_code != 200:
            return DependencyHealth(status="error", detail=f"HTTP {resp.status_code}")
        return DependencyHealth(status="ok")


def _format_statement(request: ApproachRequestBody) -> str:
    statement = request.problem.statement
    if not statement.strip() or not request.problem.examples:
        return statement
    examples = "\n\n".join(
        f"Example {i}:\nInput:\n{ex.input}\nOutput:\n{ex.output}"
        for i, ex in enumerate(request.problem.examples, 1)
    )
    return f"{statement}\n\n{examples}"


def _to_facade_request(
    request: ApproachRequestBody, *, references_n: int, harness_rounds: int
) -> ApproachRequest:
    tests = [
        ProblemTestCase(id=str(i), input_text=t.input, expected_output=t.output)
        for i, t in enumerate(request.problem.tests or (), 1)
    ]
    harness_cfg: HarnessConfig | None = None
    if request.options.harness:
        if request.options.harness_feedback is None:
            raise InvalidProblemError("harness_feedback is required when harness=true")
        rounds = (
            request.options.harness_rounds
            if request.options.harness_rounds is not None
            else harness_rounds
        )
        harness_cfg = HarnessConfig(
            feedback=request.options.harness_feedback.value,
            max_repair_rounds=rounds,
        )
    return ApproachRequest(
        problem_id=request.problem.problem_id or "inline",
        statement=_format_statement(request),
        input_spec=request.problem.input_format,
        output_spec=request.problem.output_format,
        time_limit_ms=request.problem.time_limit_ms,
        memory_limit_mb=request.problem.memory_limit_mb,
        tests=tests,
        language=request.language,
        approaches=request.n_approaches,
        harness_enabled=request.options.harness,
        harness=harness_cfg,
        references_n=references_n if request.options.references else 0,
    )


class FacadeApproachGenerator:
    """Adapter from ``ApproachGenerator`` port to ``CodegenFacade``."""

    def __init__(
        self,
        facade: CodegenFacade | Mapping[str, CodegenFacade],
        *,
        references_n: int = 2,
        references_configured: bool = False,
        harness_rounds: int = 1,
    ) -> None:
        self._facade = facade
        self._references_n = references_n
        self._references_configured = references_configured
        self._harness_rounds = harness_rounds

    def generate(self, request: ApproachRequestBody) -> GenerationOutcome:
        if request.options.references and not self._references_configured:
            raise ReferencesUnavailableError("references source is not configured")
        facade = (
            self._facade[request.language]
            if isinstance(self._facade, Mapping)
            else self._facade
        )
        try:
            facade_req = _to_facade_request(
                request,
                references_n=self._references_n,
                harness_rounds=self._harness_rounds,
            )
            result = facade.generate_approaches(facade_req)
        except JudgeUnavailable as exc:
            raise JudgeUnavailableError(str(exc)) from exc
        except LLMUnavailable as exc:
            raise LLMUnavailableError(str(exc)) from exc
        except StorageUnavailable as exc:
            raise StorageUnavailableError(str(exc)) from exc
        except QuotaExhausted as exc:
            raise QuotaExhaustedError(str(exc)) from exc
        except (InvalidProblem, HarnessConfigError) as exc:
            raise InvalidProblemError(str(exc)) from exc
        except (GroundingError, RetrievalError) as exc:
            raise ReferencesUnavailableError(str(exc)) from exc

        approaches = [
            Approach.model_validate(
                {
                    **item.approach,
                    "code": item.code,
                    "rounds": [
                        RoundVerdict(
                            round=rec.round,
                            verdict=rec.verdict,
                            detail=rec.error
                            or (
                                f"failing_test={rec.failing_test_id}"
                                if rec.failing_test_id
                                else None
                            ),
                        )
                        for rec in item.rounds
                    ],
                }
            )
            for item in result.approaches
        ]
        prompt_version = ", ".join(
            f"{step}={ver}" for step, ver in sorted(result.prompt_version.items())
        )
        log.info(
            "facade generated approaches=%d model_id=%s serving_mode=%s reference_provider=%s reference_ids=%s",
            len(approaches),
            result.model_id,
            result.serving_mode,
            result.reference_provider,
            result.reference_ids,
        )
        return GenerationOutcome(
            approaches=approaches,
            model_id=result.model_id,
            revision=result.revision,
            serving_mode=result.serving_mode,
            prompt_version=prompt_version,
            reference_provider=result.reference_provider,
            reference_ids=list(result.reference_ids),
        )
