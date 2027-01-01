"""Checks sources for changes and queues what is needed. Thin version."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from lllmm.core.gate import RESCAN_NEEDED
from lllmm.core.records import remote_file, reselect, store_listing
from lllmm.core.status import refresh_model
from lllmm.db import Database, now
from lllmm.domain import UpstreamState
from lllmm.interfaces import DownloadQueue, JobContext, Provider, UnitRequest
from lllmm.services.settings import Settings


class ModelSyncer:
    def __init__(
        self, db: Database, providers: Mapping[str, Provider], settings: Settings, queue: DownloadQueue
    ) -> None:
        self._db = db
        self._providers = providers
        self._settings = settings
        self._queue = queue

    def sync_models(self, model_ids: Sequence[int] | None, ctx: JobContext) -> None:
        ids = model_ids or [r["id"] for r in self._db.all("SELECT id FROM models")]
        for done, model_id in enumerate(ids):
            ctx.progress(done, len(ids))
            model = self._db.one("SELECT * FROM models WHERE id = ?", (model_id,))
            if model is None:
                continue
            provider = self._providers[model["provider"]]
            info = provider.get_repo(model["repo_id"])
            files = provider.list_files(info.repo_id, info.commit)
            with self._db.tx():
                store_listing(self._db, model_id, files)
                self._db.execute(
                    "UPDATE models SET commit_sha = ?, upstream_state = ?, last_checked_at = ? WHERE id = ?",
                    (info.commit, UpstreamState.OK, now(), model_id),
                )
            self.plan(model_id)

    def plan(self, model_id: int) -> None:
        reselect(self._db, self._settings, model_id)
        refresh_model(self._db, model_id)
        commit = self._db.scalar("SELECT commit_sha FROM models WHERE id = ?", (model_id,))
        units: dict[str, list[object]] = {}
        for row in self._db.all(
            "SELECT * FROM files WHERE model_id = ? AND status IN ('not_downloaded', 'update_available')",
            (model_id,),
        ):
            units.setdefault(row["unit_key"], []).append(row)
        for key, rows in units.items():
            files = tuple(remote_file(r) for r in rows)
            self._queue.enqueue(UnitRequest(model_id, key, key, commit, files))

    def rescan(self, ctx: JobContext) -> None:
        self._db.set_setting(RESCAN_NEEDED, False)
