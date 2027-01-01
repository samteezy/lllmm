from __future__ import annotations

import threading
from collections.abc import Callable

import pytest

from lllmm.container import Container
from lllmm.core.gate import RESCAN_NEEDED, ProviderGate, hold_reason
from lllmm.domain import InvalidInput, JobKind, JobStatus, NotFound
from lllmm.interfaces import JobContext
from tests.support.waiting import eventually


def finished(app: Container, job_id: int) -> bool:
    return app.jobs.get(job_id)["status"] in (JobStatus.DONE, JobStatus.FAILED)


def test_a_job_reports_progress_and_ends(app: Container) -> None:
    app.start()

    def work(ctx: JobContext) -> None:
        assert not ctx.cancelled()
        ctx.progress(3, 4, "Three of four")

    job_id = app.jobs.submit(JobKind.SYNC, work)
    eventually(lambda: finished(app, job_id))
    job = app.jobs.get(job_id)
    assert (job["status"], job["done"], job["total"], job["message"]) == ("done", 3, 4, "Three of four")
    assert job["finished_at"]


def test_errors_are_shown_only_if_they_are_meant_for_people(app: Container) -> None:
    app.start()

    def known(ctx: JobContext) -> None:
        raise InvalidInput("Pick another folder.")

    def unknown(ctx: JobContext) -> None:
        raise ValueError("secret detail")

    first, second = app.jobs.submit(JobKind.SYNC, known), app.jobs.submit(JobKind.SYNC, unknown)
    eventually(lambda: finished(app, second))
    assert app.jobs.get(first)["message"] == "Pick another folder."
    assert app.jobs.get(second)["status"] == "failed"
    assert "secret" not in (app.jobs.get(second)["message"] or "")


def test_the_same_job_is_not_queued_twice(app: Container) -> None:
    app.start()
    go = threading.Event()

    def work(ctx: JobContext) -> None:
        go.wait(5)

    first = app.jobs.submit(JobKind.SYNC, work, dedupe_key="sync:all")
    assert app.jobs.submit(JobKind.SYNC, work, dedupe_key="sync:all") == first
    other = app.jobs.submit(JobKind.PREVIEW, lambda ctx: None)
    eventually(lambda: finished(app, other), what="another kind is not held up")
    go.set()
    eventually(lambda: finished(app, first))
    assert app.jobs.submit(JobKind.SYNC, work, dedupe_key="sync:all") != first


def test_open_jobs_end_with_a_restart(make_app: Callable[[], Container]) -> None:
    job_id = make_app().jobs.submit(JobKind.SYNC, lambda ctx: None)
    job = make_app().jobs.get(job_id)
    assert job["status"] == "failed" and "restart" in (job["message"] or "")


def test_unknown_job(app: Container) -> None:
    with pytest.raises(NotFound):
        app.jobs.get(99)


def test_the_gate_holds_until_everything_is_ready(make_app: Callable[[], Container]) -> None:
    app = make_app()

    def code() -> str | None:
        reason = hold_reason(app.db, app.storage)
        return reason and reason.code

    assert code() == "setup_incomplete"
    app.settings.update({"folder": "llm", "setup_complete": True})
    assert code() is None
    app.db.set_setting(RESCAN_NEEDED, True)
    assert code() == RESCAN_NEEDED
    app.db.set_setting(RESCAN_NEEDED, False)
    (app.config.share / "llm/.lllmm-root").unlink()
    assert code() == "folder_not_mounted"


def test_a_source_pause_ends_by_itself_and_is_never_shortened() -> None:
    time = [100.0]
    gate = ProviderGate(lambda: time[0])
    gate.pause("a", 60)
    gate.pause("a", 5)
    assert (gate.remaining("a"), gate.remaining("b")) == (60, 0)
    time[0] = 161
    assert gate.remaining("a") == 0
