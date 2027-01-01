from __future__ import annotations

import pytest

from lllmm.container import Container
from lllmm.domain import ActivityKind, Level
from lllmm.services import activity


def test_newest_first_with_filters_and_pages(app: Container) -> None:
    app.db.execute("DELETE FROM activity")
    for n in range(5):
        activity.record(app.db, ActivityKind.SYNCED, str(n), level=Level.ERROR if n == 2 else Level.INFO, model_id=n)
    page = app.activity.listing(2, 2, None, None, None)
    assert ([i["message"] for i in page["items"]], page["total"]) == (["2", "1"], 5)
    assert [i["message"] for i in app.activity.listing(1, 9, None, "error", None)["items"]] == ["2"]
    assert [i["message"] for i in app.activity.listing(1, 9, 3, None, "synced")["items"]] == ["3"]


def test_old_entries_go(app: Container, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(activity, "KEEP", 3)
    for n in range(10):
        activity.record(app.db, ActivityKind.SYNCED, str(n))
    assert app.activity.listing(1, 50, None, None, None)["total"] == 3
