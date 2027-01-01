"""Models: previews, adding, listing, removing."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

from lllmm import dto
from lllmm.core import classify, selection
from lllmm.core.gate import ProviderGate
from lllmm.core.records import KEPT, create_model, find_model, rules_for
from lllmm.core.scheduler import Scheduler
from lllmm.core.sync import ModelSyncer
from lllmm.db import Database, now
from lllmm.domain import (
    PRIORITY_RANK,
    ActivityKind,
    Category,
    Conflict,
    FileHash,
    HashAlgo,
    InvalidInput,
    InvalidRef,
    JobKind,
    LllmmError,
    LocalState,
    ModelKind,
    ModelStatus,
    NotFound,
    Priority,
    RateLimited,
    RemoteFile,
    RepoInfo,
    UpstreamState,
)
from lllmm.interfaces import DownloadQueue, JobContext, Jobs, LocalFile, Provider, Space, Storage
from lllmm.logs import technical
from lllmm.services.activity import record
from lllmm.services.settings import Settings

log = logging.getLogger(__name__)

_SORT = {
    "repo_id": "m.repo_id COLLATE NOCASE",
    "status": "m.status",
    "priority": "CASE m.priority " + " ".join(f"WHEN '{p}' THEN {r}" for p, r in PRIORITY_RANK.items()) + " END",
    "local_bytes": "local_bytes",
    "last_checked_at": "m.last_checked_at",
    "last_changed_at": "m.last_changed_at",
    "added_at": "m.added_at",
}
_SELECT = """
SELECT m.*,
  (SELECT coalesce(sum(local_size), 0) FROM files f
    WHERE f.model_id = m.id AND f.local_state IN ('present', 'conflict')) AS local_bytes,
  (SELECT coalesce(sum(size), 0) FROM files f WHERE f.model_id = m.id AND f.selected) AS selected_bytes,
  (SELECT json_group_array(DISTINCT quant) FROM files f
    WHERE f.model_id = m.id AND f.category = 'weights' AND f.quant IS NOT NULL
      AND (f.selected OR f.local_state = 'present')) AS quants
FROM models m
"""


def _is_ours(row: Any, found: LocalFile) -> bool:
    """The file on disk is the one we downloaded or verified, not one the user changed or chose."""
    return (
        row["local_state"] == LocalState.PRESENT
        and row["local_hash_algo"] not in (None, KEPT)
        and not row["overwrite"]
        and (found.size, found.mtime_ns) == (row["local_size"], row["local_mtime_ns"])
    )


def like(text: str) -> str:
    """A LIKE pattern for 'contains text'. Use with ESCAPE '\\'."""
    return "%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


class Models:
    def __init__(
        self,
        db: Database,
        providers: Mapping[str, Provider],
        settings: Settings,
        storage: Storage,
        space: Space,
        jobs: Jobs,
        syncer: ModelSyncer,
        queue: DownloadQueue,
        gate: ProviderGate,
        scheduler: Scheduler,
    ) -> None:
        self._db = db
        self._providers = providers
        self._settings = settings
        self._storage = storage
        self._space = space
        self._jobs = jobs
        self._syncer = syncer
        self._queue = queue
        self._gate = gate
        self._scheduler = scheduler

    # Reading

    def listing(
        self,
        *,
        q: str | None,
        status: str | None,
        kind: str | None,
        priority: str | None,
        sort: str,
        order: str,
        page: int,
        page_size: int,
    ) -> dto.ModelList:
        where, params = ["1 = 1"], list[Any]()
        if q:
            where.append("m.repo_id LIKE ? ESCAPE '\\'")
            params.append(like(q))
        for column, value in (("status", status), ("kind", kind), ("priority", priority)):
            if value is not None:
                where.append(f"m.{column} = ?")
                params.append(value)
        clause = " AND ".join(where)
        direction = "DESC" if order == "desc" else "ASC"
        rows = self._db.all(
            f"{_SELECT} WHERE {clause} ORDER BY {_SORT[sort]} {direction}, m.id LIMIT ? OFFSET ?",
            (*params, page_size, (page - 1) * page_size),
        )
        return {
            "items": [self._model(r) for r in rows],
            "page": page,
            "page_size": page_size,
            "total": self._db.scalar(f"SELECT count(*) FROM models m WHERE {clause}", params),
        }

    def detail(self, model_id: int) -> dto.ModelDetail:
        row = self._row(model_id)
        # One quant can be there twice, as copies or different models. The size shown is what is kept.
        quants = self._db.all(
            "SELECT quant, CASE WHEN max(selected) THEN sum(size * upstream * selected) "
            "ELSE sum(size * upstream) END AS size, count(*) AS files, max(selected) AS selected, "
            "max(upstream) AS upstream, coalesce(sum(CASE WHEN local_state IN ('present', 'conflict') "
            "THEN local_size END), 0) AS local_bytes "
            "FROM files WHERE model_id = ? AND category = 'weights' AND quant IS NOT NULL "
            "GROUP BY quant ORDER BY size, quant",
            (model_id,),
        )
        blocks = self._db.all("SELECT * FROM block_rules WHERE model_id = ? ORDER BY pattern", (model_id,))
        return {
            "model": self._model(row),
            "commit": row["commit_sha"],
            "wanted_quants": json.loads(row["wanted"]),
            "quants": [
                {
                    "quant": r["quant"],
                    "size": r["size"],
                    "local_bytes": r["local_bytes"],
                    "files": r["files"],
                    "selected": bool(r["selected"]),
                    "upstream": bool(r["upstream"]),
                }
                for r in quants
            ],
            "blocks": [
                {"id": r["id"], "pattern": r["pattern"], "created_at": r["created_at"]} for r in blocks
            ],
        }

    def _row(self, model_id: int) -> Any:
        row = self._db.one(f"{_SELECT} WHERE m.id = ?", (model_id,))
        if row is None:
            raise NotFound("No such model.")
        return row

    def _model(self, r: Any) -> dto.Model:
        return {
            "id": r["id"],
            "provider": r["provider"],
            "repo_id": r["repo_id"],
            "url": self._providers[r["provider"]].repo_url(r["repo_id"]),
            "kind": ModelKind(r["kind"]),
            "priority": Priority(r["priority"]),
            "status": ModelStatus(r["status"]),
            "reason": None
            if r["reason_code"] is None
            else {"code": r["reason_code"], "text": r["reason_text"]},
            "upstream_state": UpstreamState(r["upstream_state"]),
            "quants": sorted(json.loads(r["quants"])),
            "base_models": json.loads(r["base_models"]),
            "local_bytes": r["local_bytes"],
            "selected_bytes": r["selected_bytes"],
            "added_at": r["added_at"],
            "last_checked_at": r["last_checked_at"],
            "last_changed_at": r["last_changed_at"],
            "next_check_at": self._scheduler.next_run(Priority(r["priority"])),
        }

    # Previews

    def create_preview(self, refs: Sequence[str]) -> dto.Preview:
        unique = list(dict.fromkeys(ref.strip() for ref in refs))

        def work(ctx: JobContext) -> None:
            items: list[dict[str, Any]] = []
            seen: set[tuple[str, str]] = set()
            for done, ref in enumerate(unique):
                if ctx.cancelled():
                    raise Conflict("Stopped before it finished.")
                ctx.progress(done, len(unique))
                item = self._look_up(ref)
                if item["repo_id"] is not None:
                    key = (item["_source"]["provider"], item["repo_id"].casefold())
                    if key in seen:
                        continue
                    seen.add(key)
                items.append(item)
                self._db.execute(
                    "UPDATE previews SET items = ? WHERE job_id = ?", (json.dumps(items), ctx.job_id)
                )
            ctx.progress(len(unique), len(unique))

        with self._db.tx():
            job_id = self._jobs.submit(JobKind.PREVIEW, work)
            preview_id = self._db.insert(
                "INSERT INTO previews (job_id, created_at) VALUES (?, ?)", (job_id, now())
            )
        return self.get_preview(preview_id)

    def _parse(self, ref: str) -> tuple[Provider, str]:
        """The first source that knows what this text means."""
        refusal: InvalidRef | None = None
        for provider in self._providers.values():
            try:
                return provider, provider.parse_ref(ref)
            except InvalidRef as error:
                refusal = refusal or error
        raise refusal or InvalidRef("There is no source to look this up in.")

    def _look_up(self, ref: str) -> dict[str, Any]:
        """One preview line. `_source` is what the source said, kept on the server for adding."""
        item: dict[str, Any] = {
            "ref": ref, "repo_id": None, "kind": None, "already_added": False, "gated": False,
            "base_models": [], "problem": None, "selected_bytes": 0, "quants": [], "files": [],
        }  # fmt: skip
        repo_id: str | None = None
        try:
            provider, repo_id = self._parse(ref)
            wait = self._gate.remaining(provider.name)
            if wait > 0:
                raise RateLimited(
                    f"The source asked to slow down. Try again in {int(wait) + 1} seconds.", retry_after=wait
                )
            try:
                info = provider.get_repo(repo_id)
                listing = provider.list_files(info.repo_id, info.commit)
            except RateLimited as error:
                self._gate.pause(provider.name, error.retry_after)
                raise
        except LllmmError as error:
            # A name that could not be read is not logged: it may be a token pasted by mistake.
            if repo_id is not None:
                log.warning("Preview of %s failed. %s", repo_id, error.message)
            item["problem"] = {"code": error.code, "text": error.message}
            return item
        files = classify.classify(listing)
        chosen = selection.select(files, rules_for(self._db, self._settings, None))
        quants: dict[str, list[tuple[int, bool]]] = {}
        for f in files:
            if f.category is Category.WEIGHTS and f.quant:
                quants.setdefault(f.quant, []).append((f.file.size, f.file.path in chosen.selected))
        item["repo_id"] = info.repo_id
        item["kind"] = classify.kind(files)
        item["gated"] = info.gated
        item["base_models"] = list(info.base_models)
        item["already_added"] = find_model(self._db, provider.name, info.repo_id, info.upstream_id) is not None
        if chosen.problem:
            item["problem"] = {"code": chosen.problem.code, "text": chosen.problem.text}
        item["selected_bytes"] = sum(f.file.size for f in files if f.file.path in chosen.selected)
        # With copies of one quant, the size is what would be downloaded, not all of them.
        item["quants"] = [
            {
                "quant": quant,
                "size": sum(size for size, picked in found if picked) or sum(size for size, _ in found),
                "selected": any(picked for _, picked in found),
            }
            for quant, found in quants.items()
        ]
        item["files"] = [
            {
                "path": f.file.path,
                "size": f.file.size,
                "category": f.category,
                "quant": f.quant,
                "selected": f.file.path in chosen.selected,
                "companion": f.file.path in chosen.companions,
                "has_engram": f.file.path in chosen.has_engram,
            }
            for f in files
        ]
        item["_source"] = {
            "provider": provider.name,
            "info": asdict(info),
            "files": [[f.path, f.size, f.hash.algo, f.hash.value] for f in listing],
        }
        return item

    def _preview_row(self, preview_id: int) -> tuple[Any, list[dict[str, Any]]]:
        row = self._db.one("SELECT * FROM previews WHERE id = ?", (preview_id,))
        if row is None:
            raise NotFound("No such preview. Paste the names again.")
        return row, json.loads(row["items"])

    def get_preview(self, preview_id: int) -> dto.Preview:
        row, stored = self._preview_row(preview_id)
        items: Any = [{k: v for k, v in item.items() if not k.startswith("_")} for item in stored]
        return {
            "id": preview_id,
            "job": self._jobs.get(row["job_id"]),
            "items": items,
            "selected_bytes": sum(i["selected_bytes"] for i in items if not i["already_added"]),
            "storage": self._space.snapshot(),
        }

    # Adding

    def add(self, request: dto.AddModelsRequest) -> dto.AddModelsResult:
        _, stored = self._preview_row(request["preview_id"])
        known = {i["repo_id"]: i for i in stored if i["repo_id"] is not None}
        # Everything is checked before anything is added.
        for wanted in request["items"]:
            item = known.get(wanted["repo_id"])
            if item is None:
                raise InvalidInput(f"{wanted['repo_id']} is not in this preview.")
            paths = {f["path"] for f in item["files"]}
            unknown = sorted(set(wanted.get("selected", [])) - paths)
            if unknown:
                raise InvalidInput(f"{wanted['repo_id']} has no file {unknown[0]}.")
        ids: dict[int, None] = {}
        failures: list[str] = []
        for wanted in request["items"]:
            chosen = wanted.get("selected")
            try:
                ids[self._add_one(
                    known[wanted["repo_id"]]["_source"],
                    wanted.get("priority", Priority.NORMAL),
                    None if chosen is None else set(chosen),
                )] = None  # fmt: skip
            except LllmmError as error:
                failures.append(f"{wanted['repo_id']}: {error.message}")
        if failures:
            raise Conflict(f"Added {len(ids)}. Could not add {'; '.join(failures)}")
        return {"items": [self._model(self._row(i)) for i in ids]}

    def _add_one(self, source: dict[str, Any], priority: str, chosen: set[str] | None) -> int:
        raw = source["info"]
        info = RepoInfo(
            raw["repo_id"], raw["upstream_id"], raw["commit"], raw["gated"], tuple(raw["base_models"])
        )
        provider: str = source["provider"]
        listing = [
            RemoteFile(path, size, FileHash(HashAlgo(algo), value))
            for path, size, algo, value in source["files"]
        ]
        with self._syncer.lock, self._db.tx():
            existing = find_model(self._db, provider, info.repo_id, info.upstream_id)
            if existing is not None:
                return existing
            model_id = create_model(self._db, self._settings, provider, info, listing, priority, chosen)
            record(self._db, ActivityKind.MODEL_ADDED, "Added.", model_id=model_id)
        # Not here: a file already in the folder is hashed first, which can take minutes.
        self._syncer.plan_later(model_id)
        return model_id

    # Changing

    def update(self, model_id: int, patch: dto.ModelPatch) -> dto.Model:
        self._row(model_id)
        self._db.execute("UPDATE models SET priority = ? WHERE id = ?", (patch["priority"], model_id))
        self._queue.poke()
        return self._model(self._row(model_id))

    def remove(self, model_id: int, delete_files: bool) -> dto.DeletionResult:
        if delete_files:
            self._storage.require()
        deleted = freed = 0
        with self._syncer.lock:
            model = self._row(model_id)
            self._queue.cancel_files(model_id)
            kept = own = 0
            if delete_files:
                provider, repo = model["provider"], model["repo_id"]
                # Only what we downloaded or verified. The user's own files stay and show as untracked.
                for row in self._db.all(
                    "SELECT * FROM files WHERE model_id = ? AND local_state != 'absent' ORDER BY path",
                    (model_id,),
                ):
                    try:
                        found = self._storage.stat(provider, repo, row["path"])
                        there = found is not None
                        if found is not None and not _is_ours(row, found):
                            own += 1
                            continue
                        freed += self._storage.delete(provider, repo, [row["path"]])
                        deleted += there
                    except (InvalidInput, Conflict, OSError) as error:
                        log.warning("%s: could not delete %s: %s", repo, row["path"], technical(error))
                        kept += 1
            with self._db.tx():
                record(
                    self._db,
                    ActivityKind.MODEL_REMOVED,
                    "Removed. " + (f"{deleted} files deleted." if delete_files else "Files are kept.")
                    + (f" Files changed or put there outside LLLMM and kept: {own}." if own else "")
                    + (f" {kept} could not be deleted." if kept else ""),
                    model_id=model_id,
                )  # fmt: skip
                self._db.execute("DELETE FROM models WHERE id = ?", (model_id,))
        self._queue.poke()
        return {"deleted_files": deleted, "freed_bytes": freed}

    def accept_upstream(self, model_id: int) -> dto.Job:
        model = self._row(model_id)
        if model["upstream_state"] != UpstreamState.REPLACED:
            raise Conflict("This repo has not been replaced. There is nothing to accept.")

        def work(ctx: JobContext) -> None:
            row = self._row(model_id)
            provider = self._providers[row["provider"]]
            info = self._syncer.ask(provider.name, lambda: provider.get_repo(row["repo_id"]), ctx.cancelled)
            with self._syncer.lock, self._db.tx():
                self._db.execute(
                    "UPDATE models SET upstream_id = ?, upstream_state = 'not_checked', commit_sha = NULL "
                    "WHERE id = ?",
                    (info.upstream_id, model_id),
                )
                record(
                    self._db, ActivityKind.UPSTREAM_CHANGED, "The new repo was accepted.",
                    model_id=model_id,
                )  # fmt: skip
            self._syncer.sync_models([model_id], ctx)

        return self._jobs.get(self._jobs.submit(JobKind.SYNC, work, dedupe_key=f"accept:{model_id}"))

    def start_sync(self, model_ids: Sequence[int] | None) -> dto.Job:
        ids = None if model_ids is None else sorted(set(model_ids))
        for model_id in ids or []:
            self._row(model_id)
        key = "all" if ids is None else ",".join(str(i) for i in ids)

        def work(ctx: JobContext) -> None:
            self._syncer.sync_models(ids, ctx)

        return self._jobs.get(self._jobs.submit(JobKind.SYNC, work, dedupe_key=f"sync:{key}"))

    def start_rescan(self) -> dto.Job:
        return self._jobs.get(self._jobs.submit(JobKind.RESCAN, self._syncer.rescan, dedupe_key="rescan"))
