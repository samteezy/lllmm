"""Decides what is downloaded and replaced: checks the sources, checks the folder, queues units.

The rule behind every choice here: a file is only queued for replacement if it is still exactly
what we recorded, and only a verified new version of the same set ever takes its place. When in
doubt, keep the file and say so.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Protocol

from lllmm.core import classify
from lllmm.core.gate import RESCAN_NEEDED, ProviderGate, hold_reason
from lllmm.core.records import KEPT, remote_file, reselect, set_local, store_listing, wanted_of
from lllmm.core.status import refresh_model
from lllmm.db import Database, now
from lllmm.domain import (
    OPEN_UNIT_STATUSES,
    ActivityKind,
    Category,
    Conflict,
    HashAlgo,
    InvalidInput,
    Level,
    LllmmError,
    LocalState,
    NotFound,
    ProviderError,
    RateLimited,
    RepoGated,
    RepoNotFound,
    StorageNotReady,
    UnitStatus,
    UpstreamState,
)
from lllmm.interfaces import (
    JobContext,
    LocalFile,
    Provider,
    Storage,
    UnitRequest,
)
from lllmm.logs import cause
from lllmm.services.activity import record
from lllmm.services.downloads import ControllableQueue
from lllmm.services.settings import Settings

log = logging.getLogger(__name__)

_OPEN = "status NOT IN ('done', 'cancelled')"
_PRIORITY = "CASE priority WHEN 'high' THEN 0 WHEN 'normal' THEN 1 ELSE 2 END"
_PART = re.compile(r"(-\d{3,6}-of-\d{3,6}\.\w+|\.gguf\.part\d+of\d+|\.gguf-split-[a-z]|\.\w+)$", re.I)
_DRAFT_KINDS = ("mtp", "dflash", "dspark", "eagle3")
_RETRY_SWAP = 1.0
_HASH_LATER = 64 * 1024 * 1024
"""Files larger than this are not hashed while a request waits."""


class _Stopped(LllmmError):
    code = "stopped"


def _stopped() -> _Stopped:
    return _Stopped("Stopped before it finished.")


@dataclass(frozen=True, slots=True)
class _Found:
    """What the local check wants to record about one file."""

    row: Any
    state: LocalState
    digest: str | None = None
    algo: str | None = None
    size: int | None = None
    mtime_ns: int | None = None
    overwrite: bool = False


Hasher = Callable[[Any, LocalFile, HashAlgo], str]


class _Progress(Protocol):
    def __call__(self, done: int) -> None: ...


def _judge(
    row: Any, found: LocalFile | None, digest: Hasher, *, moved: bool, full: bool
) -> _Found | None:
    """Compare one record with the disk. None: nothing to change.

    `moved` means the folder setting changed, so records describe another folder: nothing is
    "missing" here, and a file that does not match was never ours. `full` also looks again at
    conflicts that have not changed since they were found.

    A file that was ours in the folder used before keeps its hash while it is absent, so that it is
    known again when that folder comes back, even if the source no longer has it.
    """
    state = LocalState(row["local_state"])
    kept = row["local_hash_algo"] == KEPT
    ours: str | None = None if kept else row["local_hash"]
    if found is None:
        if state is LocalState.ABSENT:
            return None
        if moved or (state is LocalState.CONFLICT and row["local_hash"] is None):
            return _Found(row, LocalState.ABSENT, ours, row["local_hash_algo"] if ours else None)
        if state is LocalState.MISSING:
            return None
        return _Found(
            row, LocalState.MISSING, row["local_hash"], row["local_hash_algo"],
            row["local_size"], row["local_mtime_ns"],
        )  # fmt: skip

    unchanged = (found.size, found.mtime_ns) == (row["local_size"], row["local_mtime_ns"])
    if unchanged and (state is LocalState.PRESENT or (state is LocalState.CONFLICT and not full)):
        return None

    def present(value: str, algo: str) -> _Found:
        return _Found(row, LocalState.PRESENT, value, algo, found.size, found.mtime_ns)

    # First what we verified before, then what the source has now.
    if ours is not None:
        algo = HashAlgo(row["local_hash_algo"] or row["hash_algo"])
        fits = state is not LocalState.PRESENT or row["local_size"] in (None, found.size)
        if fits and digest(row, found, algo) == ours:
            return present(ours, algo)
    upstream: str = row["hash"]
    if upstream and found.size == row["size"]:
        if digest(row, found, HashAlgo(row["hash_algo"])) == upstream:
            return present(upstream, row["hash_algo"])
    if state is LocalState.ABSENT:
        wanted = row["selected"] and not row["blocked"] and row["upstream"]
        # A hidden hash proves nothing either way. It is checked once the hash is known.
        if ours is None and (not wanted or not upstream):
            return None
    verified = None if moved else ours
    return _Found(
        row, LocalState.CONFLICT, verified, row["local_hash_algo"] if verified else None,
        found.size, found.mtime_ns,
    )  # fmt: skip


def _stem(path: str) -> str:
    """The file's name without folder, part number and extension: the same for every split of it."""
    return _PART.sub("", path.rpartition("/")[2]).lower()


class ModelSyncer:
    def __init__(
        self,
        db: Database,
        providers: Mapping[str, Provider],
        settings: Settings,
        queue: ControllableQueue,
        storage: Storage,
        gate: ProviderGate,
        *,
        wait: Callable[[float], object] | None = None,
    ) -> None:
        self._db = db
        self._providers = providers
        self._settings = settings
        self._queue = queue
        self._storage = storage
        self._gate = gate
        self._stopping = threading.Event()
        self._wait = wait or self._stopping.wait
        self.lock = threading.RLock()
        """Held while units are worked out and queued. Take it to change records or delete files,
        so that no plan made from older records is queued afterwards."""
        self._pending: dict[int, float] = {}
        self._planning = 0
        self._overwrites: list[tuple[int, list[int]]] = []
        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None
        self._generation = 0

    # The planning thread, for callers that must not wait for hashing

    def start(self) -> None:
        self._stopping.clear()
        # Models added just before a restart were never planned.
        for row in self._db.all("SELECT id FROM models m WHERE NOT EXISTS "
                                "(SELECT 1 FROM units u WHERE u.model_id = m.id)"):  # fmt: skip
            self._pending[row["id"]] = 0.0
        self._thread = threading.Thread(target=self._run, name="planner", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stopping.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None

    def plan_later(self, model_id: int) -> None:
        """plan() in the background. Without the thread, as in tests, right away."""
        if self._thread is None:
            self.plan(model_id)
        else:
            self._defer(model_id, 0.0)

    def _defer(self, model_id: int, seconds: float) -> None:
        with self._cond:
            self._pending[model_id] = time.monotonic() + seconds
            self._cond.notify_all()

    def _run(self) -> None:
        while True:
            with self._cond:
                if self._stopping.is_set():
                    return
                moment = time.monotonic()
                ready = [i for i, at in self._pending.items() if at <= moment]
                overwrites, self._overwrites = self._overwrites, []
                if not ready and not overwrites:
                    soonest = min(self._pending.values(), default=None)
                    self._cond.wait(None if soonest is None else soonest - moment)
                    continue
                for model_id in ready:
                    del self._pending[model_id]
                self._planning = len(ready) + len(overwrites)
            for model_id, file_ids in overwrites:
                try:
                    self._overwrite(model_id, file_ids)
                except _Stopped:
                    return
                except Exception:
                    log.exception("Could not prepare the download for model %d", model_id)
                with self._cond:
                    self._planning -= 1
            for model_id in ready:
                try:
                    self.plan(model_id)
                except _Stopped:
                    return
                except Exception:
                    log.exception("Could not work out what to download for model %d", model_id)
                with self._cond:
                    self._planning -= 1

    def idle(self) -> bool:
        """Nothing is waiting to be planned."""
        with self._cond:
            return not self._pending and not self._overwrites and not self._planning

    def overwrite(self, model_id: int, file_ids: list[int]) -> None:
        """The user asked for the source's version of these files, over their own if need be.

        Their file stays where it is. It is recorded as it is now, so that the swap replaces it only
        once the new version is verified, and refuses if it changes again before that.
        """
        size = 0
        for file_id in file_ids:
            size += self._db.scalar(
                "SELECT coalesce(local_size, size) FROM files WHERE id = ? AND local_state = 'conflict'",
                (file_id,),
            ) or 0
        if self._thread is None or size <= _HASH_LATER:
            self._overwrite(model_id, file_ids)
            return
        with self._cond:
            self._overwrites.append((model_id, file_ids))
            self._cond.notify_all()

    def _overwrite(self, model_id: int, file_ids: list[int]) -> None:
        model = self._db.one("SELECT provider, repo_id FROM models WHERE id = ?", (model_id,))
        if model is None:
            return
        paths: list[str] = []
        for file_id in file_ids:
            row = self._db.one("SELECT * FROM files WHERE id = ? AND model_id = ?", (file_id, model_id))
            if row is None:
                continue
            paths.append(row["path"])
            if row["local_state"] != LocalState.CONFLICT:
                continue
            try:
                found = self._storage.stat(model["provider"], model["repo_id"], row["path"])
                if found is None:
                    result = _Found(row, LocalState.ABSENT)
                else:
                    path = self._storage.file_path(model["provider"], model["repo_id"], row["path"])
                    digest = self._storage.hash_file(path, HashAlgo(row["hash_algo"]), self._stopping.is_set)
                    result = _Found(
                        row, LocalState.PRESENT, digest.value, row["hash_algo"], found.size, found.mtime_ns,
                        overwrite=digest.value != row["hash"],
                    )
            except InterruptedError:
                raise _stopped() from None
            except (LllmmError, OSError):
                log.exception("Could not read %s", row["path"])
                continue
            with self.lock:
                self._apply(model_id, [result])
        self.plan(model_id)
        self._retry_failed(model_id, paths)

    def _retry_failed(self, model_id: int, paths: list[str]) -> None:
        """A download that gave up on one of these files gets another go."""
        wanted = set(paths)
        units = {
            r["id"]
            for r in self._db.all(
                "SELECT u.id, uf.path FROM units u JOIN unit_files uf ON uf.unit_id = u.id "
                "WHERE u.model_id = ? AND u.status = 'failed'",
                (model_id,),
            )
            if r["path"] in wanted
        }
        for unit_id in units:
            with suppress(Conflict, NotFound):
                self._queue.act(unit_id, "retry")

    def folder_changed(self) -> None:
        """A rescan that is running now is out of date and must start again."""
        self._generation += 1

    # Talking to a source

    def ask[T](
        self, provider: str, call: Callable[[], T], cancelled: Callable[[], bool] = lambda: False
    ) -> T:
        """Call a source, waiting out its rate limit as often as it takes."""
        while True:
            while (left := self._gate.remaining(provider)) > 0:
                if cancelled() or self._stopping.is_set():
                    raise _stopped()
                self._wait(min(left, 0.5))
            try:
                return call()
            except RateLimited as error:
                self._gate.pause(provider, error.retry_after)

    # Syncing

    def sync_models(self, model_ids: Sequence[int] | None, ctx: JobContext) -> list[int]:
        """Check upstream (high priority first) and queue what changed. None: all models.

        Returns the models that could not be checked."""
        self._require_go()
        ids = [
            r["id"]
            for r in self._db.all(f"SELECT id FROM models ORDER BY {_PRIORITY}, position, id")
            if model_ids is None or r["id"] in set(model_ids)
        ]
        changed = 0
        failed: list[int] = []
        for done, model_id in enumerate(ids):
            if ctx.cancelled() or self._stopping.is_set():
                raise _stopped()
            self._require_go()
            ctx.progress(done, len(ids))
            try:
                outcome = self._sync_one(model_id, ctx)
            except (_Stopped, StorageNotReady):
                raise
            except Exception:
                log.exception("Could not sync model %d", model_id)
                self._error(model_id, "Something unexpected went wrong. See the container log.")
                outcome = None
            if outcome is None:
                failed.append(model_id)
            changed += bool(outcome)
        ctx.progress(len(ids), len(ids))
        if len(ids) > 1:
            parts = [f"Checked {len(ids)} models: {changed} changed upstream"]
            if failed:
                parts.append(f"{len(failed)} could not be checked")
            record(self._db, ActivityKind.SYNCED, ", ".join(parts) + ".")
        self._queue.poke()
        return failed

    def _require_go(self) -> None:
        reason = hold_reason(self._db, self._storage)
        if reason is not None:
            raise Conflict(reason.text, code=reason.code)

    def _error(self, model_id: int, text: str) -> None:
        record(self._db, ActivityKind.ERROR, text, level=Level.ERROR, model_id=model_id)

    def _sync_one(self, model_id: int, ctx: JobContext) -> bool | None:
        """True: something changed upstream. None: the model could not be checked."""
        model = self._db.one("SELECT * FROM models WHERE id = ?", (model_id,))
        if model is None:
            return False
        provider = self._providers.get(model["provider"])
        changed: bool | None = False
        if provider is None:
            self._error(model_id, f"There is no source called {model['provider']}.")
            changed = None
        else:
            try:
                changed = self._check_upstream(model, provider, ctx)
            except RepoNotFound:
                changed = self._set_state(
                    model_id,
                    UpstreamState.REMOVED,
                    "The repo is no longer at the source, or is now private. Your files are kept.",
                )
            except RepoGated as error:
                changed = self._set_state(model_id, UpstreamState.GATED, error.message)
            except ProviderError as error:
                self._error(model_id, f"Could not check for changes. {error.message}")
                changed = None
        row = self._db.one("SELECT repo_id, upstream_state FROM models WHERE id = ?", (model_id,))
        if row is not None and changed is not None:
            log.info(
                "%s: checked. %s at the source. State: %s",
                row["repo_id"], "Something changed" if changed else "Nothing changed", row["upstream_state"],
            )  # fmt: skip
        self._check_local(model_id, cancelled=ctx.cancelled)
        self.plan(model_id)
        return changed

    def _set_state(self, model_id: int, state: UpstreamState, message: str) -> bool:
        with self._db.tx():
            old = self._db.scalar("SELECT upstream_state FROM models WHERE id = ?", (model_id,))
            self._db.execute(
                "UPDATE models SET upstream_state = ?, last_checked_at = ? WHERE id = ?",
                (state, now(), model_id),
            )
            if old != state:
                record(
                    self._db, ActivityKind.UPSTREAM_CHANGED, message, level=Level.WARNING,
                    model_id=model_id,
                )  # fmt: skip
            refresh_model(self._db, model_id)
        return old != state

    def _check_upstream(self, model: Any, provider: Provider, ctx: JobContext) -> bool | None:
        model_id: int = model["id"]
        info = self.ask(provider.name, lambda: provider.get_repo(model["repo_id"]), ctx.cancelled)
        if model["upstream_id"] not in (None, info.upstream_id):
            return self._set_state(
                model_id,
                UpstreamState.REPLACED,
                "A different repo now has this name. Nothing is updated until you accept it.",
            )
        repo_id: str = model["repo_id"]
        renamed = info.repo_id != repo_id
        if renamed:
            if not self._rename(model, info.repo_id):
                return None
            repo_id = info.repo_id

        state = UpstreamState(model["upstream_state"])
        unknown = self._db.scalar(
            "SELECT count(*) FROM files WHERE model_id = ? AND upstream AND hash = ''", (model_id,)
        )
        changed = renamed
        commit: str | None = model["commit_sha"]
        if info.commit != commit or unknown or state is not UpstreamState.OK:
            files = self.ask(
                provider.name, lambda: provider.list_files(repo_id, info.commit), ctx.cancelled
            )
            before = self._snapshot(model_id)
            with self._db.tx():
                store_listing(self._db, model_id, files)
                reselect(self._db, self._settings, model_id)
            if commit is not None:
                changed |= self._report(model_id, before)
            if any(not f.hash.value for f in files):
                self._set_state(
                    model_id,
                    UpstreamState.GATED,
                    "Gated: needs a Hugging Face token from an account that has accepted the terms.",
                )
                return changed
            commit = info.commit
        with self._db.tx():
            self._db.execute(
                "UPDATE models SET commit_sha = ?, upstream_state = ?, upstream_id = ?, base_models = ?, "
                "last_checked_at = ? WHERE id = ?",
                (commit, UpstreamState.OK, info.upstream_id, _json(info.base_models), now(), model_id),
            )
            refresh_model(self._db, model_id)
        return changed

    def _snapshot(self, model_id: int) -> dict[str, Any]:
        return {r["path"]: r for r in self._db.all("SELECT * FROM files WHERE model_id = ?", (model_id,))}

    def _report(self, model_id: int, before: dict[str, Any]) -> bool:
        gone = changed = 0
        for path, row in self._snapshot(model_id).items():
            old = before.get(path)
            if old is not None and old["upstream"] and not row["upstream"]:
                gone += old["selected"] or old["local_state"] != LocalState.ABSENT
            elif row["selected"] and (old is None or (old["hash"] and old["hash"] != row["hash"])):
                changed += 1
        if gone:
            record(
                self._db,
                ActivityKind.UPSTREAM_CHANGED,
                f"{_files(gone)} removed from the source. Local copies are kept unless a new version "
                "replaces them.",
                level=Level.WARNING,
                model_id=model_id,
            )
        if changed:
            record(
                self._db,
                ActivityKind.UPSTREAM_CHANGED,
                f"{changed} new or changed file{'' if changed == 1 else 's'} at the source.",
                model_id=model_id,
            )
        return bool(gone or changed)

    def _rename(self, model: Any, new: str) -> bool:
        model_id: int = model["id"]
        old: str = model["repo_id"]
        taken = self._db.scalar(
            "SELECT count(*) FROM models WHERE provider = ? AND repo_id = ? AND id != ?",
            (model["provider"], new, model_id),
        )
        if taken:
            self._error(
                model_id,
                f"The repo was renamed to {new}, which is mirrored as another model already. "
                "Nothing was changed. Remove one of the two.",
            )
            return False
        try:
            with self.lock:
                # Nothing may be writing below the old name while it moves.
                self._queue.cancel_files(model_id)
                self._storage.rename_repo(model["provider"], old, new)
                with self._db.tx():
                    self._db.execute("UPDATE models SET repo_id = ? WHERE id = ?", (new, model_id))
                    record(
                        self._db, ActivityKind.UPSTREAM_CHANGED, f"Renamed at the source: {old} is now {new}.",
                        model_id=model_id,
                    )  # fmt: skip
        except StorageNotReady:
            raise
        except (LllmmError, OSError) as error:
            why = error.message if isinstance(error, LllmmError) else str(error.strerror)
            log.warning("Could not rename the folder of %s to %s. %s%s", old, new, error, cause(error))
            self._error(model_id, f"The repo was renamed to {new}, but the folder could not follow. {why}")
            return False
        return True

    # Comparing the folder with the records

    def _check_local(
        self,
        model_id: int,
        *,
        everything: bool = False,
        unrecorded: bool = False,
        moved: bool = False,
        cancelled: Callable[[], bool] = lambda: False,
        progress: _Progress | None = None,
    ) -> dict[LocalState, int]:
        """Record what is on disk. By default the files that should be there; `unrecorded` only
        those we have not got, and `everything` every file. Returns how many changed to what."""
        counts: dict[LocalState, int] = {}
        state = self._storage.state()
        model = self._db.one("SELECT provider, repo_id FROM models WHERE id = ?", (model_id,))
        if model is None or not state.ready or (not everything and self._db.get_setting(RESCAN_NEEDED)):
            return counts
        provider, repo = model["provider"], model["repo_id"]

        def stop() -> bool:
            return cancelled() or self._stopping.is_set()

        def digest(row: Any, found: LocalFile, algo: HashAlgo) -> str:
            path = self._storage.file_path(provider, repo, row["path"])
            chunks = 0

            def check() -> bool:
                # Asked once before every megabyte, which makes it the measure of progress too.
                nonlocal chunks
                if progress is not None:
                    progress(done + min(chunks * 1024 * 1024, found.size))
                chunks += 1
                return stop()

            return self._storage.hash_file(path, algo, check).value

        results: list[_Found] = []
        done = 0
        for row in self._db.all("SELECT * FROM files WHERE model_id = ? ORDER BY path", (model_id,)):
            absent = row["local_state"] == LocalState.ABSENT
            wanted = row["selected"] and not row["blocked"] and row["upstream"]
            if (unrecorded and not absent) or (absent and not (wanted or everything)):
                continue
            if stop():
                raise _stopped()
            found: LocalFile | None = None
            try:
                found = self._storage.stat(provider, repo, row["path"])
                result = _judge(row, found, digest, moved=moved, full=everything)
            except (InvalidInput, Conflict):
                # A link or a folder is in the way of a file we had. It is not ours to touch.
                result = None
                if row["local_state"] == LocalState.PRESENT:
                    result = _Found(
                        row, LocalState.CONFLICT, None if moved else row["local_hash"],
                        None if moved else row["local_hash_algo"],
                    )  # fmt: skip
            except InterruptedError:
                raise _stopped() from None
            except OSError:
                log.exception("Could not read %s", row["path"])
                result = None
            if result is not None:
                results.append(result)
            if found is not None:
                done += found.size
                if progress is not None:
                    progress(done)

        after = self._storage.state()
        # The share may have gone while we looked: then "not there" means nothing.
        if not after.ready or after.root != state.root:
            return counts
        return self._apply(model_id, results)

    def _apply(self, model_id: int, results: list[_Found]) -> dict[LocalState, int]:
        counts: dict[LocalState, int] = {}
        if not results:
            return counts
        columns = ("local_state", "local_hash", "local_size", "local_mtime_ns")
        with self._db.tx():
            # A swap replaces files before it records them, so its paths are left alone.
            swapping = {
                r["path"]
                for r in self._db.all(
                    "SELECT uf.path FROM unit_files uf JOIN units u ON u.id = uf.unit_id "
                    "WHERE u.model_id = ? AND u.status = 'swapping' "
                    "UNION SELECT j.value FROM units u, json_each(u.removes) j "
                    "WHERE u.model_id = ? AND u.status = 'swapping'",
                    (model_id, model_id),
                )
            }
            for found in results:
                row = self._db.one("SELECT * FROM files WHERE id = ?", (found.row["id"],))
                if (
                    row is None
                    or row["path"] in swapping
                    or any(row[c] != found.row[c] for c in columns)
                ):
                    continue
                set_local(
                    self._db, row["id"], found.state, digest=found.digest, algo=found.algo,
                    size=found.size, mtime_ns=found.mtime_ns, overwrite=found.overwrite,
                )  # fmt: skip
                if row["local_state"] != found.state:
                    counts[found.state] = counts.get(found.state, 0) + 1
            self._report_local(model_id, counts)
            refresh_model(self._db, model_id)
        return counts

    def _report_local(self, model_id: int, counts: dict[LocalState, int]) -> None:
        if conflicts := counts.get(LocalState.CONFLICT, 0):
            record(
                self._db,
                ActivityKind.CONFLICT,
                f"{_files(conflicts)} changed or put here outside LLLMM. Nothing is overwritten. "
                "Choose what to do on the model's page.",
                level=Level.WARNING,
                model_id=model_id,
            )
        if missing := counts.get(LocalState.MISSING, 0):
            record(
                self._db,
                ActivityKind.MISSING,
                f"{_files(missing)} removed outside LLLMM.",
                level=Level.WARNING,
                model_id=model_id,
            )

    def rescan(self, ctx: JobContext) -> None:
        """Compare the folder with the records, and adopt files whose hash matches."""
        while True:
            state = self._storage.state()
            if not state.ready:
                raise StorageNotReady(state.problem.text if state.problem else "No folder is chosen.")
            generation, folder = self._generation, self._db.get_setting("folder")
            moved = bool(self._db.get_setting(RESCAN_NEEDED))
            ids = [r["id"] for r in self._db.all(f"SELECT id FROM models ORDER BY {_PRIORITY}, position, id")]
            counts = self._scan(ids, ctx, moved)
            if generation != self._generation or folder != self._db.get_setting("folder"):
                continue
            # Queued while downloads are still held, so that none runs with out of date contents.
            for model_id in ids:
                self._plan(model_id, ignore_rescan=True)
            with self._db.tx():
                if generation != self._generation or folder != self._db.get_setting("folder"):
                    continue
                self._db.set_setting(RESCAN_NEEDED, False)
                found = counts.get(LocalState.PRESENT, 0)
                if found:
                    record(self._db, ActivityKind.SYNCED, f"Rescan matched {found} file{'' if found == 1 else 's'} already in the folder.")
            break
        self._queue.poke()

    def _scan(self, ids: list[int], ctx: JobContext, moved: bool) -> dict[LocalState, int]:
        total = sum(self._bytes_here(model_id) for model_id in ids)
        before = 0
        last = -1
        counts: dict[LocalState, int] = {}

        def progress(done: int) -> None:
            nonlocal last
            # A database write for every megabyte would slow the hashing down.
            step = (before + done) // (64 * 1024 * 1024)
            if step != last:
                last = step
                ctx.progress(min(before + done, total), total)

        ctx.progress(0, total, "Comparing the folder with the records.")
        for model_id in ids:
            if ctx.cancelled() or self._stopping.is_set():
                raise _stopped()
            with self._db.tx():
                reselect(self._db, self._settings, model_id)
                refresh_model(self._db, model_id)
            here = self._bytes_here(model_id)
            for state, number in self._check_local(
                model_id, everything=True, moved=moved, cancelled=ctx.cancelled, progress=progress
            ).items():
                counts[state] = counts.get(state, 0) + number
            before += here
            state_now = self._storage.state()
            if not state_now.ready:
                raise StorageNotReady(state_now.problem.text if state_now.problem else "No folder.")
        ctx.progress(total, total)
        return counts

    def _bytes_here(self, model_id: int) -> int:
        model = self._db.one("SELECT provider, repo_id FROM models WHERE id = ?", (model_id,))
        if model is None:
            return 0
        total = 0
        for row in self._db.all("SELECT path FROM files WHERE model_id = ?", (model_id,)):
            try:
                found = self._storage.stat(model["provider"], model["repo_id"], row["path"])
            except (LllmmError, OSError):
                continue
            total += found.size if found else 0
        return total

    # Queueing

    def plan(self, model_id: int) -> None:
        """Compare records without network and queue what is needed. Call after any change."""
        with self.lock, self._db.tx():
            if self._db.one("SELECT id FROM models WHERE id = ?", (model_id,)) is None:
                return
            reselect(self._db, self._settings, model_id)
            refresh_model(self._db, model_id)
        # A file lying where a wanted one should go is looked at before anything is queued.
        # Outside the lock: hashing it can take minutes.
        self._check_local(model_id, unrecorded=True)
        self._plan(model_id)

    def _plan(self, model_id: int, *, ignore_rescan: bool = False) -> None:
        with self.lock:
            with self._db.tx():
                model = self._db.one("SELECT * FROM models WHERE id = ?", (model_id,))
                if model is None:
                    return
                self._expire_kept(model_id)
                self._expire_overwrite(model_id)
                self._forget_replaced(model_id)
                refresh_model(self._db, model_id)
            # After a folder change the records still describe the old folder.
            if not ignore_rescan and self._db.get_setting(RESCAN_NEEDED):
                return
            state = UpstreamState(model["upstream_state"])
            if state is UpstreamState.NOT_CHECKED:
                return
            ok = state is UpstreamState.OK and model["commit_sha"] is not None
            requests = self._units(model) if ok else []
            self._cancel_unwanted(model_id, {r.unit_key for r in requests})
            for request in requests:
                if self._queue.enqueue(request) is None:
                    # A swap is running. Come back when it is over.
                    if self._thread is not None:
                        self._defer(model_id, _RETRY_SWAP)

    def _expire_kept(self, model_id: int) -> None:
        """A file the user kept is a conflict again once the source has something newer."""
        changed = self._db.execute(
            "UPDATE files SET local_state = 'conflict', local_hash = NULL, local_hash_algo = NULL "
            "WHERE model_id = ? AND local_state = 'present' AND local_hash_algo = ? "
            "AND upstream AND hash != '' AND local_hash != hash",
            (model_id, KEPT),
        ).rowcount
        self._report_local(model_id, {LocalState.CONFLICT: changed})

    def _expire_overwrite(self, model_id: int) -> None:
        """The user's own file is not up for replacement once its new version is not wanted."""
        self._db.execute(
            "UPDATE files SET local_state = 'conflict', local_hash = NULL, local_hash_algo = NULL, "
            "overwrite = 0 WHERE model_id = ? AND overwrite AND local_state = 'present' "
            "AND (NOT upstream OR NOT selected OR blocked)",
            (model_id,),
        )

    def _forget_replaced(self, model_id: int) -> None:
        """Rows with nothing left to show: gone upstream, not here, and replaced or never wanted."""
        self._db.execute(
            "DELETE FROM files WHERE model_id = ? AND NOT upstream AND local_state = 'absent' "
            "AND local_hash IS NULL "
            "AND override IS NULL AND (NOT selected OR unit_key IN "
            "(SELECT unit_key FROM files WHERE model_id = ? AND upstream)) AND path NOT IN "
            f"(SELECT uf.path FROM unit_files uf JOIN units u ON u.id = uf.unit_id "
            f"WHERE u.model_id = ? AND u.{_OPEN})",
            (model_id, model_id, model_id),
        )

    def _cancel_unwanted(self, model_id: int, wanted: set[str]) -> None:
        # A download that stopped because of the user's file waits for their choice, parts and all.
        waiting = {
            r["id"]
            for r in self._db.all(
                "SELECT u.id FROM units u JOIN unit_files uf ON uf.unit_id = u.id "
                "JOIN files f ON f.model_id = u.model_id AND f.path = uf.path "
                "WHERE u.model_id = ? AND u.status = 'failed' AND f.selected AND f.local_state = 'conflict'",
                (model_id,),
            )
        }
        paths = [
            r["path"]
            for r in self._db.all(
                "SELECT uf.path, u.id, u.unit_key, u.status FROM unit_files uf JOIN units u ON u.id = uf.unit_id "
                f"WHERE u.model_id = ? AND u.{_OPEN}",
                (model_id,),
            )
            if r["unit_key"] not in wanted
            and r["id"] not in waiting
            and UnitStatus(r["status"]) in OPEN_UNIT_STATUSES - {UnitStatus.SWAPPING}
        ]
        if paths:
            try:
                self._queue.cancel_files(model_id, paths)
            except Conflict:
                log.warning("A download of model %d cannot be cancelled yet", model_id)

    def _units(self, model: Any) -> list[UnitRequest]:
        rows = self._db.all("SELECT * FROM files WHERE model_id = ? ORDER BY path", (model["id"],))
        forced = {r["path"]: Category(r["category_override"]) for r in rows if r["category_override"]}
        listed = classify.classify([remote_file(r) for r in rows if r["upstream"]], forced)
        incomplete = classify.missing_parts(listed)
        units: dict[str, list[Any]] = {}
        for row in rows:
            units.setdefault(row["unit_key"], []).append(row)
        labels = _labels(units)
        wanted = wanted_of(self._db, model["id"])

        requests: list[UnitRequest] = []
        for key, group in units.items():
            # A set the source does not hold completely replaces nothing and is not started.
            if key in incomplete:
                continue
            need = [
                r
                for r in group
                if r["selected"] and not r["blocked"] and r["upstream"] and r["hash"]
                and (
                    r["local_state"] == LocalState.ABSENT
                    or (r["local_state"] == LocalState.PRESENT and r["local_hash"] != r["hash"])
                )
            ]  # fmt: skip
            # Replacing some files of a set while another is in question would leave a mixed set.
            hold = key != "small" and any(
                r["local_state"] in (LocalState.CONFLICT, LocalState.MISSING) and r["local_hash"] != r["hash"]
                for r in group
            )
            if hold:
                need = [r for r in need if r["local_state"] == LocalState.ABSENT]
            if not need:
                continue
            requests.append(
                UnitRequest(
                    model["id"],
                    key,
                    labels[key],
                    model["commit_sha"],
                    tuple(remote_file(r) for r in need),
                    () if hold else _superseded(group, {r["path"] for r in need}),
                    _rank(group, wanted),
                )
            )
        return requests


def _superseded(group: list[Any], coming: set[str]) -> tuple[str, ...]:
    """Old files of a set that the new one takes the place of, such as the parts of another split.

    Only when the new set is complete here after the swap, and the old files are untouched. A file
    the source merely dropped is not superseded by anything and stays.
    """
    if any(r["local_state"] in (LocalState.CONFLICT, LocalState.MISSING) for r in group):
        return ()
    current: dict[str, list[Any]] = {}
    for r in group:
        if r["upstream"]:
            current.setdefault(_stem(r["path"]), []).append(r)

    def complete(new: list[Any]) -> bool:
        return all(
            r["selected"] and not r["blocked"]
            and (r["path"] in coming or (r["local_state"] == LocalState.PRESENT and r["local_hash"] == r["hash"]))
            for r in new
        )  # fmt: skip

    old = [
        r
        for r in group
        if not r["upstream"] and r["local_state"] == LocalState.PRESENT and r["local_hash_algo"] != KEPT
    ]
    removes: list[str] = []
    for r in old:
        new = current.get(_stem(r["path"]), [])
        weights = r["category"] != Category.SMALL
        if weights and new and any(n["part_count"] != r["part_count"] for n in new) and complete(new):
            removes.append(r["path"])
    # The index that listed the old parts goes with them.
    if removes:
        removes += [r["path"] for r in old if r["path"].lower().endswith(".index.json")]
    return tuple(removes)


def _rank(group: list[Any], wanted: list[list[str]]) -> int:
    """Small files first as they are tiny, then weights as the user listed them, then the rest."""
    categories = {Category(r["category"]) for r in group}
    if Category.WEIGHTS in categories:
        quant = next((r["quant"] for r in group if r["category"] == Category.WEIGHTS), None)
        return 10 + next((i for i, slot in enumerate(wanted) if quant in slot), len(wanted))
    for category, rank in (
        (Category.SMALL, 0), (Category.MMPROJ, 100), (Category.DRAFT, 200), (Category.ENGRAM, 250),
        (Category.LORA, 300),
    ):  # fmt: skip
        if category in categories:
            return rank
    return 400


def _label(key: str, group: list[Any]) -> tuple[str, str]:
    """(label, what tells it apart from another unit with the same label)."""
    rows = [r for r in group if r["upstream"]] or group
    main = next((r for r in rows if r["category"] != Category.SMALL), rows[0])
    category = Category(main["category"])
    path: str = main["path"]
    folder, _, name = path.rpartition("/")
    quant: str | None = main["quant"]
    stem = _PART.sub("", name)
    apart = " ".join(x for x in (main["variant"] or stem, folder) if x)
    match category:
        case Category.SMALL:
            return "Config and small files", folder
        case Category.WEIGHTS:
            if not classify.is_gguf(path):
                family = key.partition(":")[0]
                return "Model weights", folder or family
            return quant or stem, apart
        case Category.MMPROJ:
            return f"mmproj {quant or ''}".strip(), apart
        case Category.DRAFT:
            places = [name.lower().partition("-")[0], *folder.lower().split("/")]
            kind = next((p for p in places if p in _DRAFT_KINDS), None)
            text = f"Draft {quant or ''}".strip()
            return f"{text} ({kind})" if kind else text, apart
        case Category.ENGRAM:
            return f"Engram {quant or ''}".strip(), apart
        case Category.LORA:
            return "LoRA adapter", folder or stem
        case Category.IMATRIX:
            return "Calibration data", apart
        case _:
            return name, folder


def _labels(units: dict[str, list[Any]]) -> dict[str, str]:
    named = {key: _label(key, group) for key, group in units.items() if any(r["upstream"] for r in group)}
    seen: dict[str, int] = {}
    for label, _ in named.values():
        seen[label] = seen.get(label, 0) + 1
    result: dict[str, str] = {}
    used: set[str] = set()
    for key, (label, apart) in sorted(named.items()):
        text = f"{label}, {apart}" if seen[label] > 1 and apart else label
        number = 2
        unique = text
        while unique in used:
            unique = f"{text} {number}"
            number += 1
        used.add(unique)
        result[key] = unique
    # Units whose files are all gone upstream are never queued, but must not break a lookup.
    return {key: result.get(key, key) for key in units}


def _files(number: int) -> str:
    return "1 file was" if number == 1 else f"{number} files were"


def _json(values: Sequence[str]) -> str:
    return json.dumps(list(values))
