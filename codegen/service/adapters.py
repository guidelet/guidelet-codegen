"""Concrete adapters for non-generator ports."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx

from codegen.service.ports import GenerationOutcome, LLMUnavailableError
from codegen.service.schemas import ApproachRequestBody, DependencyHealth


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


class UnwiredGenerator:
    """Placeholder until CodegenFacade (lane A) is merged; fails jobs loudly."""

    def generate(self, request: ApproachRequestBody) -> GenerationOutcome:
        raise LLMUnavailableError("generator not wired: CodegenFacade adapter pending")
