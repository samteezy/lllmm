"""Builds the parts and connects them. The only place that knows every implementation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from lllmm.config import Config
from lllmm.core.gate import ProviderGate
from lllmm.core.jobs import JobRunner
from lllmm.core.queue import UnitQueue
from lllmm.core.space import SpaceLedger
from lllmm.core.storage import FileStorage
from lllmm.core.sync import ModelSyncer
from lllmm.db import Database
from lllmm.interfaces import (
    Activity,
    DownloadQueue,
    DownloadsService,
    FilesService,
    FoldersService,
    Jobs,
    ModelsService,
    Provider,
    SettingsService,
    Space,
    Storage,
)
from lllmm.providers.huggingface import HuggingFace
from lllmm.services.activity import ActivityLog
from lllmm.services.downloads import Downloads
from lllmm.services.files import Files
from lllmm.services.folders import Folders
from lllmm.services.models import Models
from lllmm.services.settings import Settings


@dataclass(frozen=True, slots=True)
class Container:
    config: Config
    db: Database
    storage: Storage
    space: Space
    queue: DownloadQueue
    jobs: Jobs
    settings: SettingsService
    folders: FoldersService
    models: ModelsService
    files: FilesService
    downloads: DownloadsService
    activity: Activity
    runner: JobRunner
    gate: ProviderGate

    def start(self) -> None:
        self.runner.start()
        self.queue.start()

    def stop(self) -> None:
        self.queue.stop()
        self.runner.stop()
        self.db.close()


def build(config: Config, providers: Mapping[str, Provider] | None = None) -> Container:
    """Tests pass their own providers. Nothing runs until start()."""
    db = Database(config.config_dir / "lllmm.db")
    db.migrate()

    def root() -> Path | None:
        folder = db.get_setting("folder")
        return None if folder is None else config.share / folder

    storage = FileStorage(root)
    settings = Settings(db, config, storage)
    if providers is None:
        hugging_face = HuggingFace(settings.token, config.hf_endpoint)
        providers = {hugging_face.name: hugging_face}
    gate = ProviderGate()
    runner = JobRunner(db)
    space = SpaceLedger(db, storage, settings)
    queue = UnitQueue(db)
    syncer = ModelSyncer(db, providers, settings, queue)
    models = Models(db, providers, settings, storage, space, runner, syncer)

    def changed(names: set[str]) -> None:
        if "folder" in names:
            models.start_rescan()
        queue.poke()

    settings.on_change.append(changed)
    return Container(
        config=config,
        db=db,
        storage=storage,
        space=space,
        queue=queue,
        jobs=runner,
        settings=settings,
        folders=Folders(db, config, storage, settings),
        models=models,
        files=Files(db, storage, queue, syncer),
        downloads=Downloads(db, queue),
        activity=ActivityLog(db),
        runner=runner,
        gate=gate,
    )
