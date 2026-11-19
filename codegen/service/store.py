"""File-backed JobStore: one JSON file per job, written atomically."""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path

from codegen.service.schemas import Job

_JOB_ID = re.compile(r"^[0-9a-f]{32}$")


class FileJobStore:
    def __init__(self, root: Path) -> None:
        self._root = root
        root.mkdir(parents=True, exist_ok=True)

    def _path(self, job_id: str) -> Path:
        return self._root / f"{job_id}.json"

    def save(self, job: Job) -> None:
        data = job.model_dump_json(indent=2).encode("utf-8")
        fd, tmp = tempfile.mkstemp(dir=self._root, prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self._path(job.job_id))
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def get(self, job_id: str) -> Job | None:
        if not _JOB_ID.match(job_id):
            return None
        path = self._path(job_id)
        if not path.is_file():
            return None
        return Job.model_validate_json(path.read_bytes())

    def all(self) -> Iterator[Job]:
        for path in sorted(self._root.glob("*.json")):
            if _JOB_ID.match(path.stem):
                yield Job.model_validate_json(path.read_bytes())
