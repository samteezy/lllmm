from __future__ import annotations

from dataclasses import replace

import pytest

from lllmm.container import Container
from lllmm.core.status import FileFacts, file_status, model_status, refresh_model
from lllmm.domain import FileStatus as F
from lllmm.domain import LocalState, Reason, UnitStatus, UpstreamState
from lllmm.domain import ModelStatus as M
from tests.support.seed import seed

GOOD = FileFacts(True, False, True, "new", LocalState.PRESENT, "new")


@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        (GOOD, F.UP_TO_DATE),
        (replace(GOOD, local_hash="old"), F.UPDATE_AVAILABLE),
        (replace(GOOD, local_state=LocalState.ABSENT, local_hash=None), F.NOT_DOWNLOADED),
        (replace(GOOD, local_state=LocalState.MISSING), F.MISSING_LOCAL),
        (replace(GOOD, local_state=LocalState.CONFLICT), F.CONFLICT),
        (replace(GOOD, local_state=LocalState.CONFLICT, blocked=True), F.CONFLICT),
        (replace(GOOD, blocked=True), F.BLOCKED),
        (replace(GOOD, selected=False), F.NOT_SELECTED),
        (replace(GOOD, selected=False, local_state=LocalState.MISSING), F.NOT_SELECTED),
        (replace(GOOD, upstream=False), F.REMOVED_UPSTREAM),
        (replace(GOOD, upstream=False, local_hash="old"), F.REMOVED_UPSTREAM),
        (replace(GOOD, unit_status=UnitStatus.WAITING_SPACE), F.WAITING_SPACE),
        (replace(GOOD, unit_status=UnitStatus.SWAPPING), F.DOWNLOADING),
        (replace(GOOD, unit_status=UnitStatus.FAILED, local_state=LocalState.CONFLICT), F.CONFLICT),
    ],
)
def test_file_status(facts: FileFacts, expected: F) -> None:
    assert file_status(facts)[0] is expected


def test_a_removed_file_says_whether_there_is_a_copy() -> None:
    _, kept = file_status(replace(GOOD, upstream=False))
    _, lost = file_status(replace(GOOD, upstream=False, local_state=LocalState.ABSENT))
    assert kept and "kept" in kept.text
    assert lost and "kept" not in lost.text


OK, PROBLEM = UpstreamState.OK, Reason("no_quant_match", "No Q4_K_M here.")


@pytest.mark.parametrize(
    ("upstream", "problem", "files", "expected"),
    [
        (OK, None, [F.UP_TO_DATE, F.NOT_SELECTED, F.BLOCKED], M.UP_TO_DATE),
        (OK, None, [F.UP_TO_DATE, F.REMOVED_UPSTREAM], M.UP_TO_DATE),
        (OK, None, [F.REMOVED_UPSTREAM], M.REMOVED_UPSTREAM),
        (OK, None, [F.NOT_SELECTED], M.NEEDS_SELECTION),
        (OK, None, [], M.NEEDS_SELECTION),
        (UpstreamState.NOT_CHECKED, None, [], M.NOT_CHECKED),
        (OK, PROBLEM, [F.UP_TO_DATE], M.NEEDS_SELECTION),
        (OK, Reason("parts_missing_upstream", "x"), [F.UP_TO_DATE], M.INCOMPLETE),
        (OK, None, [F.UP_TO_DATE, F.NOT_DOWNLOADED], M.INCOMPLETE),
        (OK, None, [F.QUEUED, F.DOWNLOADING, F.UP_TO_DATE], M.DOWNLOADING),
        (OK, None, [F.DOWNLOADING, F.FAILED], M.FAILED),
        (OK, None, [F.CONFLICT, F.MISSING_LOCAL, F.DOWNLOADING], M.CONFLICT),
        (UpstreamState.REMOVED, None, [F.UP_TO_DATE], M.REMOVED_UPSTREAM),
        (UpstreamState.REMOVED, None, [F.MISSING_LOCAL], M.MISSING_LOCAL),
        (UpstreamState.GATED, None, [F.NOT_DOWNLOADED], M.GATED),
        (UpstreamState.REPLACED, None, [F.CONFLICT], M.REPLACED_UPSTREAM),
    ],
)
def test_model_status(upstream: UpstreamState, problem: Reason | None, files: list[F], expected: M) -> None:
    status, reason = model_status(upstream, problem, [(f, None) for f in files])
    assert status is expected
    quiet = {M.UP_TO_DATE, M.NOT_CHECKED, M.DOWNLOADING, M.QUEUED, M.WAITING_SPACE, M.PAUSED, M.FAILED}
    if status not in quiet and not (status is M.REMOVED_UPSTREAM and upstream is OK):
        assert reason is not None and reason.text


def test_the_reason_of_a_failed_download_reaches_the_model() -> None:
    why = Reason("hash_mismatch", "Did not match its checksum.")
    assert model_status(OK, None, [(F.UP_TO_DATE, None), (F.FAILED, why)]) == (M.FAILED, why)


def test_refresh_is_stable(app: Container) -> None:
    seed(app, models=30)
    query = "SELECT id, status, reason_code FROM models ORDER BY id"
    before = [tuple(r) for r in app.db.all(query)]
    for model_id, *_ in before:
        refresh_model(app.db, model_id)
    assert [tuple(r) for r in app.db.all(query)] == before
    refresh_model(app.db, 10_000)
