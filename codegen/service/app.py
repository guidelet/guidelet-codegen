"""Composition root (A7): the single place wiring settings, adapters and app."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from codegen.service.adapters import HttpJudgeProbe, SystemClock, UnwiredGenerator
from codegen.service.api import create_app
from codegen.service.jobs import JobService
from codegen.service.settings import ServiceSettings
from codegen.service.store import FileJobStore


def build_app(settings: ServiceSettings | None = None) -> FastAPI:
    cfg = settings or ServiceSettings.from_env()
    service = JobService(
        generator=UnwiredGenerator(),
        store=FileJobStore(cfg.job_dir),
        clock=SystemClock(),
        queue_max=cfg.queue_max,
    )
    service.recover()
    app = create_app(
        service=service,
        judge=HttpJudgeProbe(
            cfg.judge_url + cfg.judge_health_path, cfg.judge_timeout_s
        ),
        api_key=cfg.api_key,
        llm_info={"model_id": cfg.model_id},
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        service.start()
        yield
        service.stop()

    app.router.lifespan_context = lifespan
    return app
