# syntax=docker/dockerfile:1
FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY codegen ./codegen
COPY config ./config
# Pilot reads REPO_ROOT/schemas and REPO_ROOT/data at construction time.
COPY schemas ./schemas
COPY data/concepts.csv data/concept_prerequisites.csv ./data/
RUN uv sync --locked --no-dev

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /data/jobs /data/runs \
    && chown -R app:app /data
USER app

ENV SERVICE_JOB_DIR=/data/jobs \
    SERVICE_RUN_DIR=/data/runs \
    SERVICE_PORT=8080
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('SERVICE_PORT','8080'), timeout=4)"

CMD ["sh", "-c", "exec uvicorn codegen.service.app:build_app --factory --host 0.0.0.0 --port ${SERVICE_PORT}"]
