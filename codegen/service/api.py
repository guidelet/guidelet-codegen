"""HTTP layer only: translate requests to JobService calls and errors to codes."""

from __future__ import annotations

import hmac
import logging
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from codegen.service.jobs import JobService, QueueFullError
from codegen.service.ports import JudgeHealthProbe, ReferencesUnavailableError
from codegen.service.schemas import (
    Accepted,
    ApproachRequestBody,
    DependencyHealth,
    ErrorBody,
    ErrorResponse,
    Health,
    JobView,
)

log = logging.getLogger(__name__)


def _error(status: int, code: str, message: str) -> JSONResponse:
    body = ErrorResponse(error=ErrorBody(code=code, message=message))
    return JSONResponse(status_code=status, content=body.model_dump())


def create_app(
    service: JobService,
    judge: JudgeHealthProbe,
    api_key: str,
    llm_info: dict[str, str],
) -> FastAPI:
    app = FastAPI(title="guidelet-codegen service", version="v1")
    expected = api_key.encode("utf-8")

    @app.middleware("http")
    async def require_api_key(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.url.path.startswith("/v1/"):
            given = request.headers.get("x-api-key", "").encode("utf-8")
            if not hmac.compare_digest(given, expected):
                return _error(401, "UNAUTHORIZED", "missing or invalid X-API-Key")
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", ()))
        return _error(422, "INVALID_PROBLEM", f"{loc}: {first.get('msg', 'invalid')}")

    @app.post(
        "/v1/approaches",
        status_code=202,
        response_model=Accepted,
        responses={
            401: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            429: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    def submit(body: ApproachRequestBody) -> Accepted | JSONResponse:
        try:
            job = service.submit(body)
        except ReferencesUnavailableError as exc:
            return _error(503, exc.code, exc.message)
        except QueueFullError:
            return _error(429, "QUEUE_FULL", "job queue is full; retry later")
        return Accepted(job_id=job.job_id, status=job.status)

    @app.get(
        "/v1/jobs/{job_id}",
        response_model=JobView,
        responses={401: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
    )
    def get_job(job_id: str) -> JobView | JSONResponse:
        job = service.get(job_id)
        if job is None:
            return _error(404, "JOB_NOT_FOUND", "no job with this id")
        return JobView.of(job)

    @app.get("/healthz", response_model=Health, responses={503: {"model": Health}})
    def healthz() -> JSONResponse:
        try:
            judge_health = judge.check()
        except Exception as exc:  # probe must never crash healthz
            log.exception("judge health probe raised")
            judge_health = DependencyHealth(status="error", detail=type(exc).__name__)
        ok = judge_health.status == "ok"
        body = Health(
            status="ok" if ok else "degraded",
            judge=judge_health,
            llm=llm_info,
            queue_depth=service.queue_depth,
        )
        return JSONResponse(status_code=200 if ok else 503, content=body.model_dump())

    return app
