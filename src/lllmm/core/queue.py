"""The download queue: which file is fetched next, and how a finished unit replaces the old files.

One dispatcher thread decides; a fixed set of workers downloads and swaps. Every decision and every
status change happens under one lock, which is never held during network or hashing work.

The swap is the dangerous part. Before the first change a journal is written to the database.
Each old file is kept beside the partial files until the database says the unit is done, so an
interrupted swap can always be finished or undone, also after a power cut.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from lllmm.core.downloader import Downloader
from lllmm.core.gate import ProviderGate, hold_reason
from lllmm.core.status import refresh_model
from lllmm.core.storage import FileStorage
from lllmm.db import Database, iso, now
from lllmm.domain import (
    OPEN_UNIT_STATUSES,
    UNIT_TRANSITIONS,
    ActivityKind,
    Conflict,
    FileGone,
    FileHash,
    HashAlgo,
    InvalidInput,
    Level,
    LllmmError,
    NotFound,
    RateLimited,
    Reason,
    RemoteFile,
    RepoGated,
    RepoNotFound,
    StorageNotReady,
    UnitStatus,
)
from lllmm.interfaces import Provider, Space, UnitRequest
from lllmm.logs import cause, size
from lllmm.services.activity import record
from lllmm.services.settings import Settings

log = logging.getLogger(__name__)

MAX_SLOTS = 8
SWAP_WORKERS = 4
RETRY_DELAYS = (10.0, 60.0, 300.0, 900.0)
"""Waits between tries. The try after the last wait is the final one."""
_SPEED_WINDOW = 5.0
_SAVE_EVERY = 1.0
_IN_ACTIVITY = (UnitStatus.DONE, UnitStatus.FAILED, UnitStatus.WAITING_SPACE)
"""Status changes that come with an entry in the activity, and so in the log."""
_NOT_OPEN = "('done', 'cancelled')"


@dataclass(eq=False)
class _Task:
    unit_id: int
    path: str | None
    """None for the task that swaps a finished unit in."""
    stop: threading.Event = field(default_factory=threading.Event)
    done: int = 0
    saved_at: float = 0.0
    samples: deque[tuple[float, int]] = field(default_factory=deque[tuple[float, int]])


class _Blocked(Exception):
    """A file is in the way that must not be touched."""

    def __init__(self, path: str, text: str) -> None:
        super().__init__(text)
        self.path = path
        self.text = text


def _edited(path: str) -> _Blocked:
    return _Blocked(
        path, f"{path} was changed or put here outside LLLMM. Choose what to do with it, then retry."
    )


class UnitQueue:
    def __init__(
        self,
        db: Database,
        storage: FileStorage,
        space: Space,
        providers: Mapping[str, Provider],
        gate: ProviderGate,
        settings: Settings,
        *,
        downloader: Downloader | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        tick: float = 0.5,
        recheck: float = 30.0,
        retry_delays: tuple[float, ...] = RETRY_DELAYS,
    ) -> None:
        self._db = db
        self._storage = storage
        self._space = space
        self._providers = providers
        self._gate = gate
        self._settings = settings
        self._downloader = downloader or Downloader()
        self._clock = clock
        self._tick = tick
        self._recheck = recheck
        self._delays = retry_delays
        self._cond = threading.Condition(threading.RLock())
        self._stopping = threading.Event()
        self._downloads: dict[tuple[int, str], _Task] = {}
        self._swaps: dict[int, _Task] = {}
        self._frozen: set[int] = set()
        """Units being changed by a caller. Nothing new starts for them."""
        self._held: str | None = None
        """Why nothing runs, as last logged."""
        self._changes = 0
        self._retried = -1
        self._rechecked = 0.0
        self._download_work: queue.SimpleQueue[_Task | None] = queue.SimpleQueue()
        self._swap_work: queue.SimpleQueue[_Task | None] = queue.SimpleQueue()
        self._threads: list[threading.Thread] = []

    # Starting and stopping

    def start(self) -> None:
        """Finish or undo interrupted swaps, then start the workers."""
        with self._cond:
            if self._threads:
                return
            self._stopping.clear()
            # Nothing is running yet, so any claim is left over from a crash.
            self._db.execute("UPDATE units SET quota_bytes = 0, disk_bytes = 0")
            for unit_id in self._ids(UnitStatus.SWAPPING):
                self._try_recover(unit_id)
            for unit_id in self._ids(UnitStatus.DOWNLOADING):
                self._move(unit_id, UnitStatus.QUEUED)
            self._clean_parts()
            self._download_work = queue.SimpleQueue()
            self._swap_work = queue.SimpleQueue()
            targets = [(self._dispatch_loop, "queue")]
            targets += [(self._download_loop, f"download-{i}") for i in range(MAX_SLOTS)]
            targets += [(self._swap_loop, f"swap-{i}") for i in range(SWAP_WORKERS)]
            self._threads = [threading.Thread(target=t, name=name, daemon=True) for t, name in targets]
            for thread in self._threads:
                thread.start()

    def stop(self) -> None:
        with self._cond:
            self._stopping.set()
            for task in [*self._downloads.values(), *self._swaps.values()]:
                task.stop.set()
            for _ in range(MAX_SLOTS):
                self._download_work.put(None)
            for _ in range(SWAP_WORKERS):
                self._swap_work.put(None)
            self._cond.notify_all()
            threads, self._threads = self._threads, []
        deadline = time.monotonic() + 10
        for thread in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        with self._cond:
            for unit_id in self._ids(UnitStatus.DOWNLOADING):
                self._move(unit_id, UnitStatus.QUEUED)

    def _clean_parts(self) -> None:
        with suppress(StorageNotReady, InvalidInput, OSError):
            keep = {
                r["id"] for r in self._db.all(f"SELECT id FROM units WHERE status NOT IN {_NOT_OPEN}")
            }
            for unit_id in self._storage.part_units():
                if unit_id not in keep:
                    self._storage.discard_parts(unit_id)

    # Changing what is queued

    def enqueue(self, request: UnitRequest) -> int | None:
        files = {f.path: f for f in request.files}
        removes = sorted(set(request.removes) - set(files))
        with self._cond:
            existing, others = self._related(request, files)
            affected = others + ([existing] if existing else [])
            if any(row["status"] == UnitStatus.SWAPPING for row in affected):
                return None
            if existing is not None and not others and self._same(existing, files, removes):
                self._refresh_details(existing, request)
                return existing["id"]
            ids = {row["id"] for row in affected}
            with self._idle(ids):
                # Waiting let go of the lock, so look again.
                existing, others = self._related(request, files)
                affected = others + ([existing] if existing else [])
                if any(row["status"] == UnitStatus.SWAPPING for row in affected):
                    return None
                for row in others:
                    # The new download takes over the files, and the user's say with them.
                    self._cancel(row["id"], give_back=False)
                if existing is None:
                    unit_id = self._insert(request, files, removes)
                else:
                    unit_id = self._replace(existing, request, files, removes)
            self._wake()
            return unit_id

    def _related(
        self, request: UnitRequest, files: dict[str, RemoteFile]
    ) -> tuple[Any | None, list[Any]]:
        """The open unit with this key, and any other open unit that would write the same paths."""
        existing = None
        others: list[Any] = []
        for row in self._db.all(
            f"SELECT * FROM units WHERE model_id = ? AND status NOT IN {_NOT_OPEN}", (request.model_id,)
        ):
            if row["unit_key"] == request.unit_key:
                existing = row
            elif any(f["path"] in files for f in self._files(row["id"])):
                others.append(row)
        return existing, others

    def _same(self, unit: Any, files: dict[str, RemoteFile], removes: list[str]) -> bool:
        have = {(f["path"], f["size"], f["hash_algo"], f["hash"]) for f in self._files(unit["id"])}
        want = {(f.path, f.size, str(f.hash.algo), f.hash.value) for f in files.values()}
        return have == want and sorted(json.loads(unit["removes"])) == removes

    def _refresh_details(self, unit: Any, request: UnitRequest) -> None:
        with self._db.tx():
            self._db.execute(
                "UPDATE units SET label = ?, rank = ?, commit_sha = ? WHERE id = ?",
                (request.label, request.rank, request.commit, unit["id"]),
            )
            # A new commit can hold a file that the old address no longer served.
            if unit["status"] == UnitStatus.FAILED and unit["commit_sha"] != request.commit:
                self._db.execute("UPDATE units SET attempts = 0 WHERE id = ?", (unit["id"],))
                self._move(unit["id"], UnitStatus.QUEUED)
        self._wake()

    def _insert(self, request: UnitRequest, files: dict[str, RemoteFile], removes: list[str]) -> int:
        with self._db.tx():
            unit_id = self._db.insert(
                "INSERT INTO units (model_id, unit_key, label, rank, commit_sha, removes, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    request.model_id, request.unit_key, request.label, request.rank,
                    request.commit, json.dumps(removes), now(),
                ),
            )  # fmt: skip
            for f in files.values():
                self._add_file(unit_id, f, 0, False)
            refresh_model(self._db, request.model_id)
            repo = self._db.scalar("SELECT repo_id FROM models WHERE id = ?", (request.model_id,))
        log.info(
            "%s: %s queued. Files: %d, %s",
            repo, request.label, len(files), size(sum(f.size for f in files.values())),
        )  # fmt: skip
        # IDs can be used again after a model is removed. Start with an empty folder.
        self._discard(unit_id)
        return unit_id

    def _replace(
        self, unit: Any, request: UnitRequest, files: dict[str, RemoteFile], removes: list[str]
    ) -> int:
        unit_id: int = unit["id"]
        kept: dict[str, tuple[int, bool]] = {}
        for old in self._files(unit_id):
            new = files.get(old["path"])
            if new is not None and (new.size, str(new.hash.algo), new.hash.value) == (
                old["size"], old["hash_algo"], old["hash"]
            ):  # fmt: skip
                kept[old["path"]] = old["bytes_done"], bool(old["verified"])
            else:
                with suppress(StorageNotReady, InvalidInput, OSError):
                    self._storage.part_path(unit_id, old["path"]).unlink(missing_ok=True)
        with self._db.tx():
            self._db.execute("DELETE FROM unit_files WHERE unit_id = ?", (unit_id,))
            for f in files.values():
                self._add_file(unit_id, f, *kept.get(f.path, (0, False)))
            self._db.execute(
                "UPDATE units SET label = ?, rank = ?, commit_sha = ?, removes = ?, attempts = 0, "
                "next_attempt_at = NULL WHERE id = ?",
                (request.label, request.rank, request.commit, json.dumps(removes), unit_id),
            )
            status = UnitStatus(self._db.scalar("SELECT status FROM units WHERE id = ?", (unit_id,)))
            self._move(unit_id, status if status is UnitStatus.PAUSED else UnitStatus.QUEUED)
        return unit_id

    def _add_file(self, unit_id: int, f: RemoteFile, done: int, verified: bool) -> None:
        self._db.execute(
            "INSERT INTO unit_files (unit_id, path, size, hash_algo, hash, bytes_done, verified) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (unit_id, f.path, f.size, f.hash.algo, f.hash.value, done, verified),
        )

    def cancel_files(self, model_id: int, paths: Iterable[str] | None = None) -> None:
        wanted = None if paths is None else set(paths)
        with self._cond:
            ids = {
                row["id"]
                for row in self._db.all(
                    f"SELECT id FROM units WHERE model_id = ? AND status NOT IN {_NOT_OPEN}", (model_id,)
                )
                if wanted is None or any(f["path"] in wanted for f in self._files(row["id"]))
            }
            with self._idle(ids):
                for unit_id in ids:
                    self._settle(unit_id)
                    self._cancel(unit_id)
            self._wake()

    @contextmanager
    def _idle(self, ids: set[int]) -> Generator[None]:
        """Stop the units' tasks and keep new ones from starting until the caller is done."""
        added = ids - self._frozen
        self._frozen |= added
        try:
            for task in self._tasks_of(ids):
                task.stop.set()
            while self._tasks_of(ids):
                self._cond.wait(0.1)
            yield
        finally:
            self._frozen -= added

    def _tasks_of(self, ids: set[int]) -> list[_Task]:
        return [t for t in [*self._downloads.values(), *self._swaps.values()] if t.unit_id in ids]

    def _settle(self, unit_id: int) -> None:
        """Make sure no swap is half done before the caller touches the unit's files."""
        if self._status(unit_id) is UnitStatus.SWAPPING:
            self._try_recover(unit_id)
            if self._status(unit_id) is UnitStatus.SWAPPING:
                raise Conflict(
                    "Files are being replaced and that cannot finish yet. Check the model folder."
                )

    def _cancel(self, unit_id: int, *, give_back: bool = True) -> None:
        status = self._status(unit_id)
        if status in OPEN_UNIT_STATUSES:
            with self._db.tx():
                if give_back:
                    # The user let this download replace their own files. Without it, those are
                    # in conflict again, so that a later sync does not replace them.
                    self._db.execute(
                        "UPDATE files SET local_state = 'conflict', local_hash = NULL, "
                        "local_hash_algo = NULL, overwrite = 0 WHERE overwrite AND local_state = 'present' "
                        "AND model_id = (SELECT model_id FROM units WHERE id = ?) "
                        "AND path IN (SELECT path FROM unit_files WHERE unit_id = ?)",
                        (unit_id, unit_id),
                    )
                self._move(unit_id, UnitStatus.CANCELLED)
            self._discard(unit_id)

    def _discard(self, unit_id: int) -> None:
        # If the folder is away, start() removes what is left over.
        with suppress(StorageNotReady, InvalidInput, OSError):
            self._storage.discard_parts(unit_id)

    # What the user does on the Downloads page

    def act(self, unit_id: int, action: str) -> None:
        """pause, resume, retry or cancel one unit. Conflict if that makes no sense now."""
        if action not in ("pause", "resume", "retry", "cancel"):
            raise InvalidInput("Unknown action.")
        with self._cond:
            unit = self._db.one("SELECT * FROM units WHERE id = ?", (unit_id,))
            if unit is None:
                raise NotFound("No such download.")
            self._check_action(action, unit)
            if action == "pause":
                self._move(unit_id, UnitStatus.PAUSED)
                for task in self._tasks_of({unit_id}):
                    task.stop.set()
            elif action == "cancel":
                with self._idle({unit_id}):
                    # It may have started its swap, or finished, while we waited.
                    current = self._db.one("SELECT * FROM units WHERE id = ?", (unit_id,))
                    if current is not None:
                        self._check_action(action, current)
                        self._cancel(unit_id)
            else:
                with self._db.tx():
                    self._db.execute(
                        "UPDATE units SET attempts = 0, next_attempt_at = NULL WHERE id = ?", (unit_id,)
                    )
                    self._move(unit_id, UnitStatus.QUEUED)
            self._wake()

    @staticmethod
    def _check_action(action: str, unit: Any) -> None:
        status = UnitStatus(unit["status"])
        if status not in OPEN_UNIT_STATUSES:
            raise Conflict("This download has already finished.")
        if status is UnitStatus.SWAPPING:
            raise Conflict("The files are being put in place. This only takes a moment.")
        if action == "pause" and status in (UnitStatus.PAUSED, UnitStatus.FAILED):
            raise Conflict("This download is not running or waiting, so it cannot be paused.")
        if action == "resume" and status is not UnitStatus.PAUSED:
            raise Conflict("This download is not paused.")
        waiting = status is UnitStatus.QUEUED and unit["next_attempt_at"] is not None
        if action == "retry" and not (waiting or status in (UnitStatus.FAILED, UnitStatus.WAITING_SPACE)):
            raise Conflict("There is nothing to retry: this download has not failed.")

    def move_to_top(self, model_id: int) -> None:
        """Put a model ahead of the others with the same priority."""
        with self._cond:
            model = self._db.one("SELECT priority, position FROM models WHERE id = ?", (model_id,))
            if model is None:
                raise NotFound("No such model.")
            first = self._db.scalar(
                "SELECT min(position) FROM models WHERE priority = ? AND id != ?",
                (model["priority"], model_id),
            )
            if first is not None and first <= model["position"]:
                self._db.execute("UPDATE models SET position = ? WHERE id = ?", (first - 1, model_id))
            self._wake()

    def poke(self) -> None:
        with self._cond:
            self._wake()

    def _wake(self) -> None:
        self._changes += 1
        self._cond.notify_all()

    def speed(self, unit_id: int | None = None) -> int:
        with self._cond:
            moment = time.monotonic()
            total = 0.0
            for task in self._downloads.values():
                if unit_id is not None and task.unit_id != unit_id:
                    continue
                self._trim(task, moment)
                if len(task.samples) > 1:
                    (start, before), (_, after) = task.samples[0], task.samples[-1]
                    total += (after - before) / max(moment - start, 0.001)
            return int(total)

    @staticmethod
    def _trim(task: _Task, moment: float) -> None:
        while task.samples and moment - task.samples[0][0] > _SPEED_WINDOW:
            task.samples.popleft()

    # Records

    def _ids(self, status: UnitStatus) -> list[int]:
        return [r["id"] for r in self._db.all("SELECT id FROM units WHERE status = ?", (status,))]

    def _files(self, unit_id: int) -> list[Any]:
        return self._db.all("SELECT * FROM unit_files WHERE unit_id = ? ORDER BY path", (unit_id,))

    def _status(self, unit_id: int) -> UnitStatus | None:
        value = self._db.scalar("SELECT status FROM units WHERE id = ?", (unit_id,))
        return None if value is None else UnitStatus(value)

    def _move(self, unit_id: int, status: UnitStatus, reason: Reason | None = None) -> None:
        """The only place that changes a unit's status."""
        with self._db.tx():
            row = self._db.one(
                "SELECT u.status, u.model_id, u.label, m.repo_id FROM units u "
                "JOIN models m ON m.id = u.model_id WHERE u.id = ?",
                (unit_id,),
            )
            if row is None:
                return
            old = UnitStatus(row["status"])
            if status is not old and status not in UNIT_TRANSITIONS[old]:
                raise Conflict(f"A download cannot go from {old} to {status}.")
            self._db.execute(
                "UPDATE units SET status = ?, reason_code = ?, reason_text = ? WHERE id = ?",
                (status, reason.code if reason else None, reason.text if reason else None, unit_id),
            )
            if status not in (UnitStatus.DOWNLOADING, UnitStatus.SWAPPING):
                self._db.execute(
                    "UPDATE units SET quota_bytes = 0, disk_bytes = 0 WHERE id = ?", (unit_id,)
                )
            if status in (UnitStatus.DONE, UnitStatus.CANCELLED):
                self._db.execute(
                    "UPDATE units SET finished_at = ?, next_attempt_at = NULL, journal = NULL WHERE id = ?",
                    (now(), unit_id),
                )
            refresh_model(self._db, row["model_id"])
        if status is not old and status not in _IN_ACTIVITY:
            log.info(
                "%s: %s went from %s to %s%s",
                row["repo_id"], row["label"], old, status, f". {reason.text}" if reason else "",
            )  # fmt: skip

    @contextmanager
    def _durable(self) -> Generator[None]:
        """A transaction that is on disk when it returns, even if the power fails right after."""
        self._db.execute("PRAGMA synchronous = FULL")
        try:
            with self._db.tx():
                yield
        finally:
            self._db.execute("PRAGMA synchronous = NORMAL")

    # Choosing what runs

    def _dispatch_loop(self) -> None:
        with self._cond:
            while not self._stopping.is_set():
                seen = self._changes
                try:
                    self._dispatch()
                except Exception:
                    log.exception("The download queue could not choose its next file")
                if self._changes == seen and not self._stopping.is_set():
                    self._cond.wait(self._tick)

    def _dispatch(self) -> None:
        held = hold_reason(self._db, self._storage)
        self._log_hold(held)
        if held is not None:
            for task in [*self._downloads.values(), *self._swaps.values()]:
                task.stop.set()
            for unit_id in self._ids(UnitStatus.DOWNLOADING):
                if not self._tasks_of({unit_id}):
                    self._move(unit_id, UnitStatus.QUEUED)
            return
        seen = self._changes
        moment = time.monotonic()
        # Waiting units are only worth asking again when something changed, or now and then.
        retry = seen != self._retried or moment - self._rechecked >= self._recheck
        slots = min(MAX_SLOTS, max(1, int(self._settings.value("parallel_downloads"))))
        stamp = iso(self._clock())
        units = self._db.all(
            "SELECT u.*, m.provider FROM units u JOIN models m ON m.id = u.model_id "
            "WHERE u.status IN ('queued', 'waiting_space', 'downloading', 'swapping') "
            "ORDER BY CASE m.priority WHEN 'high' THEN 0 WHEN 'normal' THEN 1 ELSE 2 END, "
            "m.position, m.id, u.rank, u.id"
        )
        for unit in units:
            unit_id: int = unit["id"]
            status = UnitStatus(unit["status"])
            if unit_id in self._frozen or unit_id in self._swaps:
                continue
            if status is UnitStatus.SWAPPING:
                if retry:
                    self._start_swap(unit_id)
                continue
            running = [t for t in self._downloads.values() if t.unit_id == unit_id]
            pending = [
                f["path"]
                for f in self._files(unit_id)
                if not f["verified"] and (unit_id, f["path"]) not in self._downloads
            ]
            complete = not pending and not running
            later = unit["next_attempt_at"] is not None and unit["next_attempt_at"] > stamp
            # Swapping needs no source, so a paused source does not hold it up.
            if status is UnitStatus.DOWNLOADING and complete and not later:
                self._start_swap(unit_id)
                continue
            if later or self._gate.remaining(unit["provider"]) > 0:
                if status is UnitStatus.DOWNLOADING and not running:
                    reason = unit["reason_code"]
                    self._move(
                        unit_id,
                        UnitStatus.QUEUED,
                        None if reason is None else Reason(reason, unit["reason_text"]),
                    )
                continue
            if len(self._downloads) >= slots or not (pending or complete):
                continue
            if status is not UnitStatus.DOWNLOADING:
                if status is UnitStatus.WAITING_SPACE and not retry:
                    continue
                if not self._admit(unit):
                    continue
                if complete:
                    self._start_swap(unit_id)
                    continue
            for path in pending[: slots - len(self._downloads)]:
                task = self._downloads[unit_id, path] = _Task(unit_id, path)
                self._download_work.put(task)
        if retry and len(self._downloads) < slots:
            self._retried, self._rechecked = seen, moment

    def _log_hold(self, held: Reason | None) -> None:
        code = None if held is None else held.code
        if code == self._held:
            return
        self._held = code
        if held is None:
            log.info("Syncs and downloads can run")
        else:
            log.warning("Syncs and downloads are on hold. %s", held.text)

    def _admit(self, unit: Any) -> bool:
        check = self._space.reserve(unit["id"])
        if check.ok:
            self._db.execute("UPDATE units SET next_attempt_at = NULL WHERE id = ?", (unit["id"],))
            self._move(unit["id"], UnitStatus.DOWNLOADING)
            return True
        reason = check.reason or Reason("no_space", "There is not enough space.")
        if unit["status"] != UnitStatus.WAITING_SPACE:
            record(
                self._db,
                ActivityKind.HELD,
                f"{unit['label']} is waiting for space. {reason.text}",
                level=Level.WARNING,
                model_id=unit["model_id"],
            )
        if (unit["status"], unit["reason_text"]) != (UnitStatus.WAITING_SPACE, reason.text):
            self._move(unit["id"], UnitStatus.WAITING_SPACE, reason)
        return False

    def _start_swap(self, unit_id: int) -> None:
        task = self._swaps[unit_id] = _Task(unit_id, None)
        self._swap_work.put(task)

    # Downloading one file

    def _download_loop(self) -> None:
        work = self._download_work
        while (task := work.get()) is not None:
            error: Exception | None = None
            try:
                self._download(task)
            except Exception as caught:
                error = caught
            try:
                self._download_ended(task, error)
            except Exception:
                log.exception("Could not record the end of a download")

    def _download(self, task: _Task) -> None:
        assert task.path is not None
        path = task.path
        row = self._db.one(
            "SELECT uf.size, uf.hash_algo, uf.hash, u.commit_sha, m.provider, m.repo_id FROM unit_files uf "
            "JOIN units u ON u.id = uf.unit_id JOIN models m ON m.id = u.model_id "
            "WHERE uf.unit_id = ? AND uf.path = ?",
            (task.unit_id, path),
        )

        def cancelled() -> bool:
            return task.stop.is_set() or self._stopping.is_set()

        if row is None or cancelled():
            raise InterruptedError
        provider = self._providers.get(row["provider"])
        if provider is None:
            raise InvalidInput(f"There is no source called {row['provider']}.")
        store = self._storage.pinned(self._storage.require())
        # Refuse a bad path before spending hours on it.
        store.file_path(row["provider"], row["repo_id"], path)
        have = store.part_size(task.unit_id, path)
        log.info(
            "%s: downloading %s, %s%s",
            row["repo_id"], path, size(row["size"]), f", from {size(have)}" if have else "",
        )  # fmt: skip
        began = time.monotonic()

        def progress(done: int) -> None:
            moment = time.monotonic()
            with self._cond:
                if done < task.done:
                    task.samples.clear()
                task.done = done
                task.samples.append((moment, done))
                self._trim(task, moment)
            if moment - task.saved_at >= _SAVE_EVERY:
                task.saved_at = moment
                self._save_bytes(task)

        self._downloader.fetch(
            lambda: provider.resolve_download(row["repo_id"], row["commit_sha"], path),
            store.part_path(task.unit_id, path),
            row["size"],
            FileHash(HashAlgo(row["hash_algo"]), row["hash"]),
            cancelled,
            progress,
        )
        with self._db.tx():
            self._db.execute(
                "UPDATE unit_files SET verified = 1, bytes_done = size WHERE unit_id = ? AND path = ?",
                (task.unit_id, path),
            )
            # The unit got further, so earlier failures no longer count against it.
            self._db.execute("UPDATE units SET attempts = 0 WHERE id = ?", (task.unit_id,))
        log.info(
            "%s: %s is complete and verified, after %.1f s", row["repo_id"], path, time.monotonic() - began
        )

    def _save_bytes(self, task: _Task) -> None:
        self._db.execute(
            "UPDATE unit_files SET bytes_done = ? WHERE unit_id = ? AND path = ? AND verified = 0",
            (task.done, task.unit_id, task.path),
        )

    def _download_ended(self, task: _Task, error: Exception | None) -> None:
        assert task.path is not None
        with self._cond:
            try:
                if error is not None:
                    # A rejected file has been deleted, so ask the folder and not the counter.
                    with suppress(StorageNotReady, InvalidInput, OSError):
                        task.done = self._storage.part_size(task.unit_id, task.path)
                        self._save_bytes(task)
                if error is None or isinstance(error, InterruptedError):
                    return
                unit = self._db.one(
                    "SELECT u.*, m.provider, m.repo_id FROM units u JOIN models m ON m.id = u.model_id "
                    "WHERE u.id = ?",
                    (task.unit_id,),
                )
                # Paused, cancelled or already failed: nothing more to say about it.
                if unit is None or unit["status"] != UnitStatus.DOWNLOADING:
                    return
                if isinstance(error, LllmmError):
                    log.warning(
                        "%s: downloading %s stopped. %s%s",
                        unit["repo_id"], task.path, error.message, cause(error),
                    )  # fmt: skip
                self._download_error(unit, error)
            finally:
                del self._downloads[task.unit_id, task.path]
                self._wake()

    def _download_error(self, unit: Any, error: Exception) -> None:
        if isinstance(error, StorageNotReady) or not self._storage.state().ready:
            return
        if isinstance(error, RateLimited):
            self._gate.pause(unit["provider"], error.retry_after)
            reason = Reason("rate_limited", "The source asked to slow down. This continues shortly.")
            self._move(unit["id"], UnitStatus.DOWNLOADING, reason)
        elif isinstance(error, FileGone):
            text = "The repo changed since it was last checked. Sync this model again."
            self._fail(unit, Reason("file_gone", text))
        elif isinstance(error, RepoGated | RepoNotFound | InvalidInput | Conflict):
            self._fail(unit, Reason(error.code, error.message))
        elif isinstance(error, LllmmError):
            self._try_again_later(unit, Reason(error.code, error.message))
        else:
            log.error("A download failed", exc_info=error)
            text = "Something unexpected went wrong. See the container log."
            self._try_again_later(unit, Reason("internal_error", text))

    def _try_again_later(self, unit: Any, reason: Reason) -> None:
        stamp = self._clock()
        # Several files failing together, as when the network drops, count as one try.
        if unit["next_attempt_at"] is not None and unit["next_attempt_at"] > iso(stamp):
            return
        attempts = int(unit["attempts"]) + 1
        self._db.execute("UPDATE units SET attempts = ? WHERE id = ?", (attempts, unit["id"]))
        if attempts > len(self._delays):
            text = f"{reason.text} Stopped after {attempts} tries."
            self._fail(unit, Reason(reason.code, text))
            return
        wait = timedelta(seconds=self._delays[attempts - 1])
        self._db.execute(
            "UPDATE units SET next_attempt_at = ? WHERE id = ?", (iso(stamp + wait), unit["id"])
        )
        self._move(unit["id"], UnitStatus.DOWNLOADING, reason)
        log.warning(
            "%s failed try %d of %d. Next try in %d seconds",
            unit["label"], attempts, len(self._delays) + 1, wait.total_seconds(),
        )  # fmt: skip

    def _fail(self, unit: Any, reason: Reason) -> None:
        for task in self._tasks_of({unit["id"]}):
            task.stop.set()
        with self._db.tx():
            self._db.execute("UPDATE units SET next_attempt_at = NULL WHERE id = ?", (unit["id"],))
            self._move(unit["id"], UnitStatus.FAILED, reason)
            record(
                self._db,
                ActivityKind.CONFLICT if reason.code == "conflict" else ActivityKind.ERROR,
                f"{unit['label']} failed. {reason.text}",
                level=Level.ERROR,
                model_id=unit["model_id"],
            )

    # Swapping a finished unit in

    def _swap_loop(self) -> None:
        work = self._swap_work
        while (task := work.get()) is not None:
            self._run_swap(task)

    def _run_swap(self, task: _Task) -> None:
        progressed = False
        try:
            if self._status(task.unit_id) is UnitStatus.SWAPPING:
                self._apply(task.unit_id)
            else:
                self._swap(task)
            progressed = True
        except (InterruptedError, StorageNotReady):
            pass
        except Exception as error:
            log.error("Could not put downloaded files in place", exc_info=error)
            with self._cond, suppress(Exception):
                unit = self._db.one("SELECT * FROM units WHERE id = ?", (task.unit_id,))
                # A unit that is already swapping keeps its journal and is tried again later.
                if unit is not None and unit["status"] == UnitStatus.DOWNLOADING:
                    text = "The files could not be put in place. Check the model folder."
                    self._try_again_later(unit, Reason("swap_failed", text))
        finally:
            with self._cond:
                del self._swaps[task.unit_id]
                if progressed:
                    self._wake()
                else:
                    self._cond.notify_all()

    def _swap(self, task: _Task) -> None:
        """Check that nothing unexpected is in the way, write the journal, then replace."""

        def cancelled() -> bool:
            return task.stop.is_set() or self._stopping.is_set()

        unit = self._db.one(
            "SELECT u.*, m.provider, m.repo_id FROM units u JOIN models m ON m.id = u.model_id "
            "WHERE u.id = ?",
            (task.unit_id,),
        )
        if unit is None or unit["status"] != UnitStatus.DOWNLOADING:
            return
        if hold_reason(self._db, self._storage) is not None:
            raise InterruptedError
        root = self._storage.require()
        store = self._storage.pinned(root)
        files = self._files(task.unit_id)
        lost = [f for f in files if not self._has_part(store, task.unit_id, f["path"], f["size"])]
        if lost:
            with self._cond, self._db.tx():
                for f in lost:
                    self._db.execute(
                        "UPDATE unit_files SET verified = 0, bytes_done = 0 WHERE id = ?", (f["id"],)
                    )
                if self._status(task.unit_id) is UnitStatus.DOWNLOADING:
                    self._move(task.unit_id, UnitStatus.QUEUED)
            return

        try:
            journal = self._plan_swap(store, unit, files, cancelled)
        except (_Blocked, InvalidInput, Conflict) as error:
            with self._cond:
                if not cancelled() and self._status(task.unit_id) is UnitStatus.DOWNLOADING:
                    self._refuse(unit, error)
            return
        journal["root"] = str(root)
        with self._cond:
            if cancelled():
                raise InterruptedError
            if self._status(task.unit_id) is not UnitStatus.DOWNLOADING:
                return
            with self._durable():
                self._move(task.unit_id, UnitStatus.SWAPPING)
                self._save_journal(task.unit_id, journal)
        self._apply(task.unit_id)

    def _refuse(self, unit: Any, error: _Blocked | LllmmError) -> None:
        with self._db.tx():
            if isinstance(error, _Blocked):
                self._db.execute(
                    "UPDATE files SET local_state = 'conflict', overwrite = 0 WHERE model_id = ? AND path = ?",
                    (unit["model_id"], error.path),
                )
                self._fail(unit, Reason("conflict", error.text))
            else:
                self._fail(unit, Reason(error.code, error.message))

    @staticmethod
    def _has_part(store: FileStorage, unit_id: int, path: str, size: int) -> bool:
        part = store.part_path(unit_id, path)
        return part.is_file() and part.stat().st_size == size

    def _plan_swap(
        self, store: FileStorage, unit: Any, files: list[Any], cancelled: Callable[[], bool]
    ) -> dict[str, Any]:
        provider, repo = unit["provider"], unit["repo_id"]
        records = {
            r["path"]: r
            for r in self._db.all("SELECT * FROM files WHERE model_id = ?", (unit["model_id"],))
        }
        targets = {f["path"] for f in files}
        removes = [p for p in json.loads(unit["removes"]) if p not in targets]
        if not store.case_sensitive():
            present = {p for p, r in records.items() if r["local_state"] == "present"}
            names = targets | (present - set(removes))
            for path in targets:
                if any(n != path and n.casefold() == path.casefold() for n in names):
                    raise InvalidInput(
                        f"{path} differs from another file only in capital letters, "
                        "and this folder's file system cannot hold both."
                    )

        def current(path: str, new: tuple[int, FileHash] | None) -> list[int] | None:
            """Size and time of the file that may be replaced. _Blocked if it may not."""
            if not store.exists(provider, repo, path):
                return None
            found = store.stat(provider, repo, path)
            if found is None:
                raise _Blocked(path, f"A folder is where the file {path} should go. Move it, then retry.")
            full = store.file_path(provider, repo, path)
            seen = [found.size, found.mtime_ns]
            row = records.get(path)
            if row is not None and row["local_state"] in ("present", "missing") and row["local_hash"]:
                if found.size == row["local_size"]:
                    if found.mtime_ns == row["local_mtime_ns"]:
                        return seen
                    algo = HashAlgo(row["local_hash_algo"] or row["hash_algo"])
                    if store.hash_file(full, algo, cancelled).value == row["local_hash"]:
                        return seen
            # The same bytes as the new version: replacing them loses nothing.
            if new is not None and found.size == new[0]:
                if store.hash_file(full, new[1].algo, cancelled) == new[1]:
                    return seen
            raise _edited(path)

        plan: dict[str, Any] = {"undo": None, "files": [], "removes": []}
        for f in files:
            wanted = FileHash(HashAlgo(f["hash_algo"]), f["hash"])
            plan["files"].append(
                {
                    "path": f["path"],
                    "size": f["size"],
                    "algo": f["hash_algo"],
                    "hash": f["hash"],
                    # Moving keeps the time, so a placed file is known again without reading it.
                    "new_mtime": store.part_path(unit["id"], f["path"]).stat().st_mtime_ns,
                    "old": current(f["path"], (f["size"], wanted)),
                }
            )
        for path in removes:
            plan["removes"].append({"path": path, "old": current(path, None)})
        # Left over from an earlier try; it would be mistaken for the current old file.
        for entry in [*plan["files"], *plan["removes"]]:
            store.backup_path(unit["id"], entry["path"]).unlink(missing_ok=True)
        return plan

    def _save_journal(self, unit_id: int, journal: dict[str, Any]) -> None:
        self._db.execute("UPDATE units SET journal = ? WHERE id = ?", (json.dumps(journal), unit_id))

    def _try_recover(self, unit_id: int) -> None:
        try:
            self._apply(unit_id)
        except (InterruptedError, StorageNotReady):
            pass
        except Exception:
            log.exception("An interrupted file swap could not be finished yet")

    def _apply(self, unit_id: int) -> None:
        """Carry out a journal, from wherever an earlier run of this stopped."""
        unit = self._db.one(
            "SELECT u.*, m.provider, m.repo_id FROM units u JOIN models m ON m.id = u.model_id "
            "WHERE u.id = ?",
            (unit_id,),
        )
        if unit is None or unit["status"] != UnitStatus.SWAPPING:
            return
        journal: dict[str, Any] = json.loads(unit["journal"])
        # Always in the folder the swap started in, also if the setting has changed since.
        root = Path(journal["root"])
        store = self._storage.pinned(root)
        if not store.state().ready:
            if root.exists():
                raise StorageNotReady("The model folder is not mounted.")
            text = "The folder was removed while files were being replaced. Sync this model again."
            with self._cond, self._durable():
                self._db.execute("UPDATE units SET journal = NULL WHERE id = ?", (unit_id,))
                self._fail(unit, Reason("folder_changed", text))
            return
        provider, repo = unit["provider"], unit["repo_id"]
        if journal["undo"] is not None:
            self._undo(store, unit, journal)
            return

        def is_new(entry: dict[str, Any]) -> bool:
            found = store.stat(provider, repo, entry["path"])
            if found is None or found.size != entry["size"]:
                return False
            if found.mtime_ns == entry["new_mtime"]:
                return True
            full = store.file_path(provider, repo, entry["path"])
            digest = store.hash_file(full, HashAlgo(entry["algo"]), self._stopping.is_set)
            return digest.value == entry["hash"]

        def unchanged(entry: dict[str, Any]) -> bool:
            found = store.stat(provider, repo, entry["path"])
            return found is not None and [found.size, found.mtime_ns] == entry["old"]

        try:
            for entry in journal["files"]:
                path = entry["path"]
                part = store.part_path(unit_id, path)
                if not part.is_file():
                    if not is_new(entry):
                        raise InvalidInput("A downloaded file was lost before it could be put in place.")
                    continue
                backup = store.backup_path(unit_id, path)
                if store.exists(provider, repo, path):
                    # Checked even with a backup made: it may have changed since an earlier run.
                    if not unchanged(entry):
                        raise _edited(path)
                    if not backup.is_file():
                        store.keep_old(provider, repo, path, backup)
                store.place(part, provider, repo, path)
        except (_Blocked, LllmmError, OSError) as error:
            # A share that went away is not a reason to undo: carry on when it is back.
            if isinstance(error, StorageNotReady) or not store.state().ready:
                raise StorageNotReady("The model folder is not mounted.") from error
            if isinstance(error, InterruptedError):
                raise
            if isinstance(error, _Blocked):
                journal["undo"] = ["conflict", error.text, error.path]
            elif isinstance(error, LllmmError):
                journal["undo"] = [error.code, error.message, None]
            else:
                text = f"The files could not be replaced: {error.strerror}. Check the model folder."
                journal["undo"] = ["swap_failed", text, None]
            with self._durable():
                self._save_journal(unit_id, journal)
            self._undo(store, unit, journal)
            return

        removed: list[str] = []
        for entry in journal["removes"]:
            path = entry["path"]
            try:
                if store.exists(provider, repo, path):
                    if not unchanged(entry):
                        continue
                    backup = store.backup_path(unit_id, path)
                    backup.unlink(missing_ok=True)
                    store.keep_old(provider, repo, path, backup)
                store.delete(provider, repo, [path])
                removed.append(path)
            except (LllmmError, OSError):
                # The new set is complete. A leftover old part does no harm and is reported.
                log.exception("Could not remove a replaced file")
                record(
                    self._db,
                    ActivityKind.ERROR,
                    f"The old file {path} could not be removed.",
                    level=Level.WARNING,
                    model_id=unit["model_id"],
                )
        self._commit(store, unit, journal, removed)

    def _commit(
        self, store: FileStorage, unit: Any, journal: dict[str, Any], removed: list[str]
    ) -> None:
        provider, repo, model_id = unit["provider"], unit["repo_id"], unit["model_id"]
        found = {e["path"]: store.stat(provider, repo, e["path"]) for e in journal["files"]}
        replaced = bool(removed) or any(e["old"] for e in journal["files"])
        count = len(journal["files"])
        # After a folder change the records belong to the new folder, and the rescan sets them.
        current = self._storage.state().root
        recorded = current is not None and str(current) == journal["root"]
        with self._durable():
            for entry in journal["files"]:
                if not recorded:
                    break
                local = found[entry["path"]]
                self._db.execute(
                    "UPDATE files SET local_state = ?, local_hash = ?, local_hash_algo = ?, "
                    "local_size = ?, local_mtime_ns = ?, overwrite = 0 WHERE model_id = ? AND path = ?",
                    (
                        "present" if local else "missing", entry["hash"], entry["algo"], entry["size"],
                        local.mtime_ns if local else None, model_id, entry["path"],
                    ),
                )  # fmt: skip
            for path in removed:
                if not recorded:
                    break
                self._db.execute(
                    "UPDATE files SET local_state = 'absent', local_hash = NULL, local_hash_algo = NULL, "
                    "local_size = NULL, local_mtime_ns = NULL, overwrite = 0 WHERE model_id = ? AND path = ?",
                    (model_id, path),
                )
            self._db.execute("UPDATE models SET last_changed_at = ? WHERE id = ?", (now(), model_id))
            record(
                self._db,
                ActivityKind.UPDATED if replaced else ActivityKind.DOWNLOADED,
                f"{unit['label']}: {count} file{'s' if count != 1 else ''} "
                f"{'updated' if replaced else 'downloaded'}.",
                model_id=model_id,
            )
            self._move(unit["id"], UnitStatus.DONE)
        with suppress(StorageNotReady, InvalidInput, OSError):
            store.discard_parts(unit["id"])

    def _undo(self, store: FileStorage, unit: Any, journal: dict[str, Any]) -> None:
        """Put the old files back and fail the unit."""
        provider, repo, unit_id = unit["provider"], unit["repo_id"], unit["id"]
        code, text, conflict = journal["undo"]
        if not store.state().ready:
            raise StorageNotReady("The model folder is not mounted.")

        def ours_or_gone(entry: dict[str, Any]) -> bool:
            """Whether putting the old file back would destroy nothing of the user's."""
            if not store.exists(provider, repo, entry["path"]):
                return True
            found = store.stat(provider, repo, entry["path"])
            if found is None or found.size != entry.get("size"):
                return False
            full = store.file_path(provider, repo, entry["path"])
            return store.hash_file(full, HashAlgo(entry["algo"])).value == entry["hash"]

        for entry in [*journal["files"], *journal["removes"]]:
            path = entry["path"]
            if path == conflict:
                continue
            backup = store.backup_path(unit_id, path)
            if backup.is_file():
                if ours_or_gone(entry):
                    store.place(backup, provider, repo, path)
            elif "hash" in entry and entry["old"] is None:
                part = store.part_path(unit_id, path)
                if not part.is_file() and store.exists(provider, repo, path) and ours_or_gone(entry):
                    store.unplace(provider, repo, path, part)
        present = {
            e["path"]: self._has_part(store, unit_id, e["path"], e["size"]) for e in journal["files"]
        }
        with self._cond, self._durable():
            for path, there in present.items():
                self._db.execute(
                    "UPDATE unit_files SET verified = ?, bytes_done = CASE WHEN ? THEN size ELSE 0 END "
                    "WHERE unit_id = ? AND path = ?",
                    (there, there, unit_id, path),
                )
            if conflict is not None:
                self._db.execute(
                    "UPDATE files SET local_state = 'conflict', overwrite = 0 WHERE model_id = ? AND path = ?",
                    (unit["model_id"], conflict),
                )
            self._db.execute("UPDATE units SET journal = NULL WHERE id = ?", (unit_id,))
            self._fail(unit, Reason(code, text))
