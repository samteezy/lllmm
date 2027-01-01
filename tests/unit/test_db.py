from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from lllmm import db as module
from lllmm.db import Database, now


@pytest.fixture
def db(tmp_path: Path) -> Iterator[Database]:
    db = Database(tmp_path / "test.db")
    db.migrate()
    yield db
    db.close()


def test_migrating_twice_changes_nothing(db: Database) -> None:
    version = db.scalar("PRAGMA user_version")
    db.set_setting("a", [1])
    db.migrate()
    assert db.scalar("PRAGMA user_version") == version > 0
    assert db.get_setting("a") == [1]


def test_a_failed_migration_leaves_no_trace(
    db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "0999_bad.sql").write_text("CREATE TABLE half (x); SELECT nonsense;")
    monkeypatch.setattr(module, "MIGRATIONS", tmp_path)
    before = db.scalar("PRAGMA user_version")
    with pytest.raises(sqlite3.Error):
        db.migrate()
    assert db.scalar("PRAGMA user_version") == before
    assert db.one("SELECT 1 FROM sqlite_master WHERE name = 'half'") is None


def test_transactions_roll_back_and_nest(db: Database) -> None:
    with pytest.raises(RuntimeError), db.tx():
        db.set_setting("a", 1)
        with db.tx():
            db.set_setting("b", 2)
        raise RuntimeError
    assert db.get_setting("a") is None and db.get_setting("b") is None


def test_writers_in_many_threads(db: Database) -> None:
    db.set_setting("n", 0)

    def add() -> None:
        for _ in range(50):
            with db.tx():
                db.set_setting("n", db.get_setting("n") + 1)

    threads = [threading.Thread(target=add) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert db.get_setting("n") == 400


def test_usable_again_after_close(db: Database) -> None:
    db.set_setting("a", 1)
    db.close()
    assert db.get_setting("a") == 1


def test_closing_while_another_thread_works(db: Database) -> None:
    started, results = threading.Event(), list[int]()

    def count() -> None:
        started.set()
        for _ in range(200):
            results.append(db.scalar("SELECT count(*) FROM sqlite_master"))

    thread = threading.Thread(target=count)
    thread.start()
    started.wait()
    db.close()
    thread.join()
    assert len(results) == 200


def test_times_sort_as_text() -> None:
    first, second = now(), now()
    assert first <= second and first.endswith("Z") and len(first) == 24
