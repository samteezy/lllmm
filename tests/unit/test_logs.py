"""What ends up in the container log, and what must not."""

from __future__ import annotations

import http.client
import logging
import urllib.error

import pytest

from lllmm import logs
from lllmm.container import Container
from lllmm.domain import ActivityKind, Conflict, InvalidInput, JobKind, Level
from lllmm.interfaces import JobContext
from lllmm.providers.huggingface import HuggingFace
from lllmm.services import activity
from lllmm.web.app import create_app
from tests.support.waiting import eventually


@pytest.fixture(autouse=True)
def everything(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)


def test_a_message_stays_on_one_line() -> None:
    record = logging.LogRecord("x", logging.INFO, "", 0, "%s", ("a\nb\x1b[1mé",), None)
    assert logs.Formatter("%(message)s").format(record) == "a\\nb\\x1b[1mé"


def test_errors_are_described_without_addresses() -> None:
    assert logs.technical(urllib.error.URLError(OSError(5, "Broken"))) == "OSError: [Errno 5] Broken"
    assert logs.technical(Conflict("In the way.")) == "Conflict: In the way."
    assert logs.technical(http.client.InvalidURL("https://cdn/?Signature=x")) == "InvalidURL"
    assert logs.cause(Conflict("x")) == ""


def test_sizes() -> None:
    assert [logs.size(n) for n in (999, 1000, 4_700_000_000, 10**16)] == ["999 B", "1.0 kB", "4.7 GB", "10000.0 TB"]


def test_activity_is_logged_at_its_level(app: Container, caplog: pytest.LogCaptureFixture) -> None:
    activity.record(app.db, ActivityKind.ERROR, "Broken.", level=Level.ERROR, repo_id="acme/repo")
    assert ("lllmm.services.activity", logging.ERROR, "acme/repo: Broken.") in caplog.record_tuples


def test_jobs_are_logged_with_the_cause(app: Container, caplog: pytest.LogCaptureFixture) -> None:
    app.start()

    def work(ctx: JobContext) -> None:
        raise InvalidInput("Cannot write.") from PermissionError(13, "Permission denied")

    app.jobs.submit(JobKind.SYNC, lambda ctx: None)
    app.jobs.submit(JobKind.SYNC, work)
    eventually(lambda: "Job 2 (sync) failed" in caplog.text)
    assert "Job 1 (sync) finished in" in caplog.text
    assert "Cannot write. (PermissionError: [Errno 13] Permission denied)" in caplog.text


def test_requests(app: Container, caplog: pytest.LogCaptureFixture) -> None:
    client = create_app(app).test_client()

    def lines() -> list[tuple[int, str]]:
        found = [(r.levelno, r.getMessage()) for r in caplog.records if r.name == "lllmm.api.requests"]
        caplog.clear()
        return found

    client.get("/api/v1/status")
    client.get("/api/v1/models/99")
    assert lines() == []
    client.patch("/api/v1/settings", json={"parallel_downloads": 3})
    client.patch("/api/v1/settings", json={"parallel_downloads": 300})
    client.get("/", headers={"Host": "lllmm.example.com"})
    (ok, changed), (refused, why), (_, host) = lines()
    assert ok == logging.INFO and changed.startswith("PATCH /api/v1/settings from 127.0.0.1: 200 in ")
    assert refused == logging.WARNING and "parallel_downloads must be at most 8." in why
    assert "'lllmm.example.com'" in host


def test_a_token_pasted_as_a_name_is_not_logged(app: Container, caplog: pytest.LogCaptureFixture) -> None:
    app.start()
    job = app.models.create_preview(["hf_secret"])["job"]["id"]
    eventually(lambda: app.jobs.get(job)["status"] == "done")
    assert "hf_secret" not in caplog.text


def test_why_hugging_face_cannot_be_reached(caplog: pytest.LogCaptureFixture) -> None:
    provider = HuggingFace(lambda: "hf_secret", "http://127.0.0.1:1")
    with pytest.raises(Exception, match="Could not reach"):
        provider.get_repo("acme/repo")
    assert "GET /api/models/acme/repo: ConnectionRefusedError: [Errno 111]" in caplog.text
    assert "hf_secret" not in caplog.text
