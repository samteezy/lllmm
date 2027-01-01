"""The folder picker, and model folders on disk that no model uses."""

from __future__ import annotations

import os

from lllmm import dto
from lllmm.config import Config
from lllmm.db import Database
from lllmm.domain import InvalidInput
from lllmm.interfaces import Storage
from lllmm.services.settings import Settings

MAX_FOLDERS = 1000


class Folders:
    def __init__(self, db: Database, config: Config, storage: Storage, settings: Settings) -> None:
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
            # Synology keeps @eaDir, #recycle and dot folders next to the user's own.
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

    # Thin versions

    def untracked(self) -> dto.UntrackedList:
        return {"items": []}

    def adopt(self, path: str) -> dto.Job:
        raise InvalidInput("Not available yet.")

    def delete(self, path: str) -> dto.DeletionResult:
        raise InvalidInput("Not available yet.")
