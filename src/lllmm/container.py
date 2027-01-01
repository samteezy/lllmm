"""Builds the parts and connects them. The only place that knows every implementation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from lllmm.config import Config
from lllmm.core.downloader import Downloader
from lllmm.core.gate import RESCAN_NEEDED, ProviderGate
from lllmm.core.jobs import JobRunner
from lllmm.core.queue import UnitQueue
from lllmm.core.scheduler import Scheduler
from lllmm.core.space import SpaceLedger
from lllmm.core.speed import SpeedLimit, limit_now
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
from lllmm.services.sharing import Sharing


@dataclass(frozen=True, slots=True)
class Container:
    config: Config
    db: Database
    storage: Storage
    space: Space
    queue: DownloadQueue
    jobs: Jobs
    settings: SettingsService
    sharing: Sharing
    folders: FoldersService
    models: ModelsService
    files: FilesService
    downloads: DownloadsService
    activity: Activity
    runner: JobRunner
    gate: ProviderGate
    syncer: ModelSyncer
    scheduler: Scheduler
    speed: SpeedLimit

    def start(self) -> None:
        self.runner.start()
        self.queue.start()
        # After the queue, which first finishes any swap that a crash interrupted.
        self.syncer.start()
        self.scheduler.start()

    def stop(self) -> None:
        self.scheduler.stop()
        self.syncer.stop()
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
    speed = SpeedLimit(lambda: limit_now(settings))
    queue = UnitQueue(
        db, storage, space, providers, gate, settings, downloader=Downloader(limit=speed)
    )
    syncer = ModelSyncer(db, providers, settings, queue, storage, gate)
    scheduler = Scheduler(db, storage, settings, runner, syncer)
    models = Models(db, providers, settings, storage, space, runner, syncer, queue, gate, scheduler)

    def changed(names: set[str]) -> None:
        if "folder" in names and db.get_setting(RESCAN_NEEDED):
            syncer.folder_changed()
            models.start_rescan()
        if "hf_token" in names:
            gated = [r["id"] for r in db.all("SELECT id FROM models WHERE upstream_state = 'gated'")]
            if gated:
                models.start_sync(gated)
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
        sharing=Sharing(db, config.share_port),
        folders=Folders(db, config, storage, settings, providers, runner, syncer),
        models=models,
        files=Files(db, storage, queue, syncer, settings),
        downloads=Downloads(db, queue),
        activity=ActivityLog(db),
        runner=runner,
        gate=gate,
        syncer=syncer,
        scheduler=scheduler,
        speed=speed,
    )
