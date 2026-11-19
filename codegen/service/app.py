"""Composition root (A7): the single place wiring settings, adapters and app."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from codegen.facade import CodegenFacade, FacadeConfig
from codegen.grounding import (
    GroundingError,
    ReferenceProvider,
    resolve_reference_provider,
)
from codegen.judge.http_client import HTTPJudgeClient
from codegen.llm.client import LLMClient
from codegen.retrieval import (
    JsonlReferenceSource,
    RetrievalError,
    register_jsonl_provider,
)
from codegen.service.adapters import (
    FacadeApproachGenerator,
    HttpJudgeProbe,
    SystemClock,
)
from codegen.service.api import create_app
from codegen.service.jobs import JobService
from codegen.service.ports import ApproachGenerator
from codegen.service.settings import ServiceSettings, ServiceSettingsError
from codegen.service.store import FileJobStore
from config.settings import LLMSettings

_SUPPORTED_LANGUAGES = ("cpp17", "python3")


def _build_facade_generator(cfg: ServiceSettings) -> FacadeApproachGenerator:
    llm_cfg = LLMSettings.from_env()
    llm = LLMClient.from_env(raw_output_dir=cfg.run_dir / "llm")
    judge = HTTPJudgeClient(cfg.judge_url, cfg.judge_api_key)
    facade_cfg = FacadeConfig(model_id=cfg.model_id, api_style=llm_cfg.api_style)
    if cfg.references_file is None:
        facade = CodegenFacade(llm=llm, judge=judge, config=facade_cfg)
        return FacadeApproachGenerator(
            facade, references_n=cfg.references_n, references_configured=False
        )

    register_jsonl_provider()
    facades: dict[str, CodegenFacade] = {}
    for lang in _SUPPORTED_LANGUAGES:
        try:
            provider: ReferenceProvider = resolve_reference_provider(
                "jsonl",
                path=cfg.references_file,
                limit=cfg.references_n,
                language=lang,
            )
            if isinstance(provider, JsonlReferenceSource):
                provider.validate_ready()
        except (RetrievalError, GroundingError) as exc:
            raise ServiceSettingsError(str(exc)) from exc
        facades[lang] = CodegenFacade(
            llm=llm,
            judge=judge,
            reference_provider=provider,
            config=facade_cfg,
        )
    return FacadeApproachGenerator(
        facades, references_n=cfg.references_n, references_configured=True
    )


def build_app(
    settings: ServiceSettings | None = None,
    *,
    generator: ApproachGenerator | None = None,
) -> FastAPI:
    cfg = settings or ServiceSettings.from_env()
    if generator is None:
        generator = _build_facade_generator(cfg)

    service = JobService(
        generator=generator,
        store=FileJobStore(cfg.job_dir),
        clock=SystemClock(),
        queue_max=cfg.queue_max,
        references_available=cfg.references_file is not None,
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
