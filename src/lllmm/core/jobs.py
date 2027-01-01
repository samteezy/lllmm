"""Background jobs: long tasks that a request starts and the page follows."""

from __future__ import annotations

import logging
import queue
import threading
import time

from lllmm import dto
from lllmm.db import Database, now
from lllmm.domain import JobKind, JobStatus, LllmmError, NotFound
from lllmm.interfaces import JobWork
from lllmm.logs import cause

log = logging.getLogger(__name__)


class _Context:
    def __init__(self, db: Database, job_id: int, stopping: threading.Event) -> None:
        self._db = db
        self._job_id = job_id
        self._stopping = stopping

    @property
    def job_id(self) -> int:
        return self._job_id

    def progress(self, done: int, total: int, message: str | None = None) -> None:
        self._db.execute(
            "UPDATE jobs SET done = ?, total = ?, message = coalesce(?, message) WHERE id = ?",
            (done, total, message, self._job_id),
        )

    def cancelled(self) -> bool:
        return self._stopping.is_set()


class JobRunner:
    """Runs jobs of one kind one after another, and different kinds side by side.

    A long sync therefore does not hold up a preview that the user is waiting for.
    """

    def __init__(self, db: Database) -> None:
        self._db = db
        # Work lives in memory, so a job that was open at shutdown cannot continue.
        db.execute(
            "UPDATE jobs SET status = ?, message = 'Interrupted by a restart.', finished_at = ? "
            "WHERE status IN ('queued', 'running')",
            (JobStatus.FAILED, now()),
        )
        self._queues: dict[JobKind, queue.Queue[tuple[int, JobWork] | None]] = {
            kind: queue.Queue() for kind in JobKind
        }
        self._threads: list[threading.Thread] = []
        self._stopping = threading.Event()

    def start(self) -> None:
        for kind, waiting in self._queues.items():
            thread = threading.Thread(
                target=self._run, args=(kind, waiting), name=f"jobs-{kind}", daemon=True
            )
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        self._stopping.set()
        for waiting in self._queues.values():
            waiting.put(None)
        for thread in self._threads:
            thread.join(timeout=10)

    def submit(self, kind: JobKind, work: JobWork, *, dedupe_key: str | None = None) -> int:
        with self._db.tx():
            if dedupe_key is not None:
                existing = self._db.scalar(
                    "SELECT id FROM jobs WHERE dedupe_key = ? AND status IN ('queued', 'running')",
                    (dedupe_key,),
                )
                if existing is not None:
                    return int(existing)
            job_id = self._db.insert(
                "INSERT INTO jobs (kind, dedupe_key, created_at) VALUES (?, ?, ?)",
                (kind, dedupe_key, now()),
            )
        self._queues[kind].put((job_id, work))
        return job_id

    def get(self, job_id: int) -> dto.Job:
        row = self._db.one("SELECT * FROM jobs WHERE id = ?", (job_id,))
        if row is None:
            raise NotFound("No such job.")
        return {
            "id": row["id"],
            "kind": JobKind(row["kind"]),
            "status": JobStatus(row["status"]),
            "message": row["message"],
            "done": row["done"],
            "total": row["total"],
            "created_at": row["created_at"],
            "finished_at": row["finished_at"],
        }

    def _run(self, kind: JobKind, waiting: queue.Queue[tuple[int, JobWork] | None]) -> None:
        while (item := waiting.get()) is not None:
            job_id, work = item
            if self._stopping.is_set():
                return
            self._db.execute("UPDATE jobs SET status = 'running' WHERE id = ?", (job_id,))
            log.info("Job %d (%s) started", job_id, kind)
            began = time.monotonic()
            try:
                work(_Context(self._db, job_id, self._stopping))
            except LllmmError as error:
                log.warning("Job %d (%s) failed. %s%s", job_id, kind, error.message, cause(error))
                self._finish(job_id, JobStatus.FAILED, error.message)
            except Exception:
                log.exception("Job %d (%s) failed", job_id, kind)
                self._finish(job_id, JobStatus.FAILED, "Unexpected error. See the container log.")
            else:
                log.info("Job %d (%s) finished in %.1f s", job_id, kind, time.monotonic() - began)
                self._finish(job_id, JobStatus.DONE, None)

    def _finish(self, job_id: int, status: JobStatus, message: str | None) -> None:
        self._db.execute(
            "UPDATE jobs SET status = ?, message = coalesce(?, message), finished_at = ? WHERE id = ?",
            (status, message, now(), job_id),
        )
