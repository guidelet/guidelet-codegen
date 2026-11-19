"""Composition root (A7): the single place wiring settings, adapters and app."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from codegen.facade import CodegenFacade, FacadeConfig
from codegen.judge.http_client import HTTPJudgeClient
from codegen.llm.client import LLMClient
from codegen.service.adapters import (
    FacadeApproachGenerator,
    HttpJudgeProbe,
    SystemClock,
)
from codegen.service.api import create_app
from codegen.service.jobs import JobService
from codegen.service.ports import ApproachGenerator
from codegen.service.settings import ServiceSettings
from codegen.service.store import FileJobStore
from config.settings import LLMSettings


def build_app(
    settings: ServiceSettings | None = None,
    *,
    generator: ApproachGenerator | None = None,
) -> FastAPI:
    cfg = settings or ServiceSettings.from_env()
    if generator is None:
        llm_cfg = LLMSettings.from_env()
        llm = LLMClient.from_env()
        judge = HTTPJudgeClient(cfg.judge_url, cfg.judge_api_key)
        facade = CodegenFacade(
            llm=llm,
            judge=judge,
            config=FacadeConfig(model_id=cfg.model_id, api_style=llm_cfg.api_style),
        )
        generator = FacadeApproachGenerator(
            facade, references_n=cfg.references_n, references_configured=False
        )

    service = JobService(
        generator=generator,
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
