"""The folder picker, and model folders on disk that no model uses."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping

from lllmm import dto
from lllmm.config import Config
from lllmm.core.records import create_model, find_model
from lllmm.core.sync import ModelSyncer
from lllmm.db import Database
from lllmm.domain import ActivityKind, Conflict, InvalidInput, JobKind, NotFound, Priority
from lllmm.interfaces import JobContext, Jobs, LocalFile, Provider, Storage
from lllmm.logs import technical
from lllmm.services.activity import record
from lllmm.services.settings import Settings

log = logging.getLogger(__name__)

MAX_FOLDERS = 1000


class Folders:
    def __init__(
        self,
        db: Database,
        config: Config,
        storage: Storage,
        settings: Settings,
        providers: Mapping[str, Provider],
        jobs: Jobs,
        syncer: ModelSyncer,
    ) -> None:
        self._providers = providers
        self._jobs = jobs
        self._syncer = syncer
        self._db = db
        self._config = config
        self._storage = storage
        self._settings = settings

    def browse(self, path: str) -> dto.Folder:
        share = self._config.share.resolve()
        here = self._settings.resolve_folder(path)
        relative = "" if here == share else here.relative_to(share).as_posix()
        folders: list[dto.FolderFolders] = []
        try:
            # Some NAS systems keep @eaDir, #recycle and dot folders next to the user's own.
            names = sorted(
                (
                    e.name
                    for e in os.scandir(here)
                    if e.name[0] not in ".@#" and e.is_dir(follow_symlinks=False)
                ),
                key=str.casefold,
            )
        except OSError as error:
            raise InvalidInput("This folder cannot be read.") from error
        for name in names[:MAX_FOLDERS]:
            folders.append({"name": name, "path": f"{relative}/{name}".lstrip("/")})
        return {
            "path": relative,
            "parent": relative.rpartition("/")[0] if relative else None,
            "writable": os.access(here, os.W_OK | os.X_OK),
            "folders": folders,
        }

    # Model folders on disk that no model uses

    def _untracked(self) -> list[tuple[dto.UntrackedFolder, list[LocalFile]]]:
        # Capitals are ignored, so that a model's own folder can never be taken for a stray one.
        used = {
            (r["provider"], r["repo_id"].casefold())
            for r in self._db.all("SELECT provider, repo_id FROM models")
        }
        found: list[tuple[dto.UntrackedFolder, list[LocalFile]]] = []
        for provider, repo_id in self._storage.list_repos():
            if (provider, repo_id.casefold()) in used:
                continue
            try:
                files = self._storage.list_local(provider, repo_id)
            except (InvalidInput, Conflict, OSError):
                continue
            if files:
                folder: dto.UntrackedFolder = {
                    "provider": provider,
                    "repo_id": repo_id,
                    "path": f"{provider}/{repo_id}",
                    "size": sum(f.size for f in files),
                    "files": len(files),
                }
                found.append((folder, files))
        return found

    def _find(self, path: str) -> tuple[dto.UntrackedFolder, list[LocalFile]]:
        """Only a folder that is listed as untracked right now is accepted, whatever the text says."""
        self._storage.require()
        for folder, files in self._untracked():
            if folder["path"] == path:
                return folder, files
        raise NotFound("There is no such untracked folder. Reload the page.")

    def untracked(self) -> dto.UntrackedList:
        if not self._storage.state().ready:
            return {"items": []}
        return {"items": [folder for folder, _ in self._untracked()]}

    def adopt(self, path: str) -> dto.Job:
        folder, _ = self._find(path)
        if folder["provider"] not in self._providers:
            raise InvalidInput(f"There is no source called {folder['provider']}.")
        job = self._jobs.submit(
            JobKind.RESCAN, lambda ctx: self._adopt(path, ctx), dedupe_key=f"adopt:{path}"
        )
        return self._jobs.get(job)

    def _adopt(self, path: str, ctx: JobContext) -> None:
        folder, files = self._find(path)
        provider = self._providers[folder["provider"]]
        ctx.progress(0, 1, f"Looking up {folder['repo_id']}.")
        info = self._syncer.ask(provider.name, lambda: provider.get_repo(folder["repo_id"]), ctx.cancelled)
        listing = self._syncer.ask(
            provider.name, lambda: provider.list_files(info.repo_id, info.commit), ctx.cancelled
        )
        here = {f.path for f in files} & {f.path for f in listing}
        with self._syncer.lock:
            if find_model(self._db, provider.name, info.repo_id, info.upstream_id) is not None:
                raise Conflict(f"{info.repo_id} is mirrored already.")
            if info.repo_id != folder["repo_id"]:
                self._storage.rename_repo(provider.name, folder["repo_id"], info.repo_id)
            with self._db.tx():
                model_id = create_model(
                    self._db, self._settings, provider.name, info, listing, Priority.NORMAL, here
                )
                record(self._db, ActivityKind.MODEL_ADDED, "Added from its folder.", model_id=model_id)
        # Hashes what is there before anything is queued.
        self._syncer.plan(model_id)
        ctx.progress(1, 1)

    def delete(self, path: str) -> dto.DeletionResult:
        with self._syncer.lock:
            folder, files = self._find(path)
            deleted = freed = 0
            kept = 0
            for file in files:
                try:
                    freed += self._storage.delete(folder["provider"], folder["repo_id"], [file.path])
                    deleted += 1
                except (InvalidInput, Conflict, OSError) as error:
                    log.warning("%s: could not delete %s: %s", path, file.path, technical(error))
                    kept += 1
            record(
                self._db,
                ActivityKind.DELETED,
                f"Deleted the untracked folder {path}: {deleted} file{'' if deleted == 1 else 's'}."
                + (f" {kept} could not be deleted." if kept else ""),
                repo_id=folder["repo_id"],
            )
        return {"deleted_files": deleted, "freed_bytes": freed}
