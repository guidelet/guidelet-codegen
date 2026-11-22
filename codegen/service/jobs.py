"""Job lifecycle: bounded queue, one sequential worker, crash recovery."""

from __future__ import annotations

import logging
import threading
import uuid
from collections import deque

from codegen.service.ports import (
    ApproachGenerator,
    Clock,
    GenerationError,
    JobStore,
    ReferencesUnavailableError,
)
from codegen.service.schemas import (
    ApproachRequestBody,
    ErrorBody,
    Job,
    JobResult,
    JobStatus,
    Provenance,
)

log = logging.getLogger(__name__)


class QueueFullError(Exception):
    """The bounded job queue has no free slot."""


class JobService:
    def __init__(
        self,
        generator: ApproachGenerator,
        store: JobStore,
        clock: Clock,
        queue_max: int,
        *,
        references_available: bool = True,
    ) -> None:
        self._generator = generator
        self._store = store
        self._clock = clock
        self._queue_max = queue_max
        self._references_available = references_available
        self._queue: deque[str] = deque()
        self._cond = threading.Condition()
        self._stopping = False
        self._thread: threading.Thread | None = None

    def recover(self) -> None:
        """Fail interrupted running jobs; re-enqueue jobs that never started."""
        queued: list[Job] = []
        for job in self._store.all():
            if job.status is JobStatus.RUNNING:
                job.status = JobStatus.FAILED
                job.finished_at = self._clock.now()
                job.error = ErrorBody(
                    code="INTERRUPTED",
                    message="service restarted while the job was running",
                )
                self._store.save(job)
            elif job.status is JobStatus.QUEUED:
                queued.append(job)
        with self._cond:
            for job in sorted(queued, key=lambda j: j.created_at):
                self._queue.append(job.job_id)
            self._cond.notify()

    @property
    def queue_depth(self) -> int:
        with self._cond:
            return len(self._queue)

    def submit(self, request: ApproachRequestBody) -> Job:
        if request.options.references and not self._references_available:
            raise ReferencesUnavailableError("references source is not configured")
        with self._cond:
            if len(self._queue) >= self._queue_max:
                raise QueueFullError
            job = Job(
                job_id=uuid.uuid4().hex,
                status=JobStatus.QUEUED,
                created_at=self._clock.now(),
                request=request,
            )
            self._store.save(job)
            self._queue.append(job.job_id)
            self._cond.notify()
        return job

    def get(self, job_id: str) -> Job | None:
        return self._store.get(job_id)

    def run_next(self, block: bool = False) -> bool:
        """Run one queued job. Returns False if nothing was run."""
        with self._cond:
            while block and not self._queue and not self._stopping:
                self._cond.wait()
            if not self._queue:
                return False
            job_id = self._queue.popleft()
        job = self._store.get(job_id)
        if job is None or job.status is not JobStatus.QUEUED:
            return True
        job.status = JobStatus.RUNNING
        job.started_at = self._clock.now()
        self._store.save(job)
        try:
            outcome = self._generator.generate(job.request)
        except GenerationError as exc:
            job.status = JobStatus.FAILED
            job.error = ErrorBody(code=exc.code, message=exc.message)
        except Exception:
            log.exception("job %s crashed", job_id)
            job.status = JobStatus.FAILED
            job.error = ErrorBody(code="INTERNAL", message="unexpected generator error")
        else:
            job.status = JobStatus.SUCCEEDED
            job.result = JobResult(approaches=outcome.approaches)
            job.provenance = Provenance(
                model_id=outcome.model_id,
                revision=outcome.revision,
                serving_mode=outcome.serving_mode,
                prompt_version=outcome.prompt_version,
                reference_provider=outcome.reference_provider,
                reference_ids=list(outcome.reference_ids),
            )
        job.finished_at = self._clock.now()
        self._store.save(job)
        return True

    def start(self) -> None:
        def loop() -> None:
            while not self._stopping:
                self.run_next(block=True)

        self._thread = threading.Thread(target=loop, name="job-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._cond:
            self._stopping = True
            self._cond.notify_all()
