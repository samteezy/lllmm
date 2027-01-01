"""What the parts may expect of each other. Implementations are checked against these by pyright."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, TypedDict

from lllmm import dto
from lllmm.domain import (
    Category,
    ClassifiedFile,
    DownloadTarget,
    FileHash,
    HashAlgo,
    JobKind,
    ModelKind,
    Reason,
    RemoteFile,
    RepoInfo,
)

Cancelled = Callable[[], bool]
"""Asked regularly during long work. True means stop now."""


class Provider(Protocol):
    """A source of models. Every implementation must pass tests/support/provider_contract.py.

    All calls may raise RateLimited, RepoNotFound, RepoGated or (temporary) ProviderError.
    They must be safe to call from several threads.
    """

    @property
    def name(self) -> str:
        """Short and permanent: stored in the database and used as a folder name."""
        ...

    def parse_ref(self, text: str) -> str:
        """Turn a slug or URL into a repo ID. Raises InvalidRef. No network."""
        ...

    def repo_url(self, repo_id: str) -> str: ...

    def get_repo(self, repo_id: str) -> RepoInfo:
        """Follows renames: the result's repo_id is the current name."""
        ...

    def list_files(self, repo_id: str, commit: str) -> list[RemoteFile]:
        """All files at one commit. Hashes are empty where the source hides them (gated repos)."""
        ...

    def resolve_download(self, repo_id: str, commit: str, path: str) -> DownloadTarget:
        """A fresh address for one file at one commit. Raises FileGone if it is not there.

        The headers may hold credentials. They are meant for exactly this URL: whoever fetches it
        must not send them on to another host if that URL redirects.
        """
        ...


@dataclass(frozen=True, slots=True)
class SelectionRules:
    """The user's defaults, or one model's own choices."""

    wanted: tuple[tuple[str, ...], ...]
    """Fallback lists of quant labels. One quant is chosen per list."""
    mmproj: tuple[str, ...]
    draft: tuple[str, ...]
    engram: tuple[str, ...] = ()
    """Unlike the two above, no match means no file: these can be larger than the model."""
    include_loras: bool = True
    overrides: dict[str, bool] = field(default_factory=dict[str, bool])
    """Path to the user's explicit choice. Beats every rule except the block list."""
    blocked: tuple[str, ...] = ()
    """Paths, or patterns with * and ?. Beats everything."""


@dataclass(frozen=True, slots=True)
class Selection:
    selected: frozenset[str]
    blocked: frozenset[str]
    wanted: tuple[tuple[str, ...], ...]
    """The rules' wanted lists, with each list that matched cut down to the quant it chose.

    Stored with the model, so that deleting that quant later does not select the next fallback.
    """
    problem: Reason | None = None
    """Set when the user has to choose, for example because no wanted quant exists."""
    companions: frozenset[str] = frozenset()
    """Projectors, drafts and engram tables that are selected with any model file, whether or not
    there is one now."""
    has_engram: frozenset[str] = frozenset()
    """Model files that hold a table as good as the engram companion, which is then not selected."""


class Classifier(Protocol):
    def classify(
        self, files: Sequence[RemoteFile], overrides: dict[str, Category] | None = None
    ) -> list[ClassifiedFile]: ...

    def kind(self, files: Sequence[ClassifiedFile]) -> ModelKind: ...

    def select(self, files: Sequence[ClassifiedFile], rules: SelectionRules) -> Selection: ...

    def missing_parts(self, files: Sequence[ClassifiedFile]) -> dict[str, list[int]]:
        """Unit keys of split sets that the repo itself does not hold completely, each with the
        first numbers that are missing."""
        ...


@dataclass(frozen=True, slots=True)
class StorageState:
    ready: bool
    root: Path | None
    problem: Reason | None = None


@dataclass(frozen=True, slots=True)
class LocalFile:
    path: str
    size: int
    mtime_ns: int


@dataclass(frozen=True, slots=True)
class FileContent:
    repo_id: str
    path: str
    size: int
    """Of the whole file, which can be more than data holds."""
    data: bytes


class Storage(Protocol):
    """The only code that touches the model folder."""

    def state(self) -> StorageState:
        """Checks the marker file, so an unmounted share is noticed. Cheap enough to call often."""
        ...

    def require(self) -> Path:
        """The root folder, or StorageNotReady."""
        ...

    def prepare(self, root: Path) -> None:
        """Make a folder usable: check that it is writable and put the marker file in it."""
        ...

    def file_path(self, provider: str, repo_id: str, path: str) -> Path:
        """Raises InvalidInput if it would be outside the model's folder."""
        ...

    def part_path(self, unit_id: int, path: str) -> Path:
        """Where a download is kept until its whole unit is verified. Same volume as the root."""
        ...

    def discard_parts(self, unit_id: int) -> None: ...

    def stat(self, provider: str, repo_id: str, path: str) -> LocalFile | None: ...

    def read(self, provider: str, repo_id: str, path: str, limit: int) -> bytes | None:
        """The start of a file, at most limit bytes. None if there is no such file."""
        ...

    def hash_file(self, path: Path, algo: HashAlgo, cancelled: Cancelled | None = None) -> FileHash:
        """Reads the whole file in chunks. Raises InterruptedError when cancelled."""
        ...

    def list_local(self, provider: str, repo_id: str) -> list[LocalFile]: ...

    def list_repos(self) -> list[tuple[str, str]]:
        """(provider, repo_id) of every model folder on disk."""
        ...

    def delete(self, provider: str, repo_id: str, paths: Iterable[str]) -> int:
        """Delete files and folders left empty. Returns bytes freed. Missing files are fine."""
        ...

    def rename_repo(self, provider: str, old: str, new: str) -> None:
        """Follow an upstream rename. Raises Conflict if the new folder already exists."""
        ...

    def disk(self) -> tuple[int, int]:
        """(free, total) bytes of the volume."""
        ...


@dataclass(frozen=True, slots=True)
class SpaceCheck:
    ok: bool
    reason: Reason | None = None


class Space(Protocol):
    def reserve(self, unit_id: int) -> SpaceCheck:
        """Claim quota and disk space for a whole unit, in one step. Repeating it is harmless."""
        ...

    def release(self, unit_id: int) -> None: ...

    def snapshot(self) -> dto.Storage: ...


@dataclass(frozen=True, slots=True)
class UnitRequest:
    model_id: int
    unit_key: str
    label: str
    commit: str
    files: tuple[RemoteFile, ...]
    """Only the files that need downloading."""
    removes: tuple[str, ...] = ()
    """Paths of the old set that the new one supersedes. Deleted as part of the swap."""
    rank: int = 0


class DownloadQueue(Protocol):
    """Runs units. Owns the units and unit_files tables."""

    def start(self) -> None:
        """Finish or undo interrupted swaps, then start the workers."""
        ...

    def stop(self) -> None:
        """Stop soon and keep partial files. Running units go back to queued."""
        ...

    def enqueue(self, request: UnitRequest) -> int | None:
        """Add or replace the open unit with the same model and key. Same content: no change.

        Parts already downloaded with the same hash are kept. None: a swap is running, try later.
        """
        ...

    def cancel_files(self, model_id: int, paths: Iterable[str] | None = None) -> None:
        """Cancel open units holding any of these paths (None: all) and wait until they stopped.

        Afterwards it is safe to delete the files.
        """
        ...

    def poke(self) -> None:
        """Something changed (space, limit, priority): look for work now."""
        ...

    def speed(self, unit_id: int | None = None) -> int:
        """Bytes per second now, of one unit or of everything."""
        ...


JobWork = Callable[["JobContext"], None]


class JobContext(Protocol):
    @property
    def job_id(self) -> int: ...

    def progress(self, done: int, total: int, message: str | None = None) -> None: ...

    def cancelled(self) -> bool: ...


class Jobs(Protocol):
    def submit(self, kind: JobKind, work: JobWork, *, dedupe_key: str | None = None) -> int:
        """Run work in the background. An open job with the same key is returned instead."""
        ...

    def get(self, job_id: int) -> dto.Job: ...


class Syncer(Protocol):
    def sync_models(self, model_ids: Sequence[int] | None, ctx: JobContext) -> list[int]:
        """Check upstream (high priority first) and queue what changed. None: all models.

        Returns the models that could not be checked."""
        ...

    def plan(self, model_id: int) -> None:
        """Compare records without network and queue what is needed. Call after any change."""
        ...

    def rescan(self, ctx: JobContext) -> None:
        """Compare the folder with the records, and adopt files whose hash matches."""
        ...


class Activity(Protocol):
    def listing(
        self, page: int, page_size: int, model_id: int | None, level: str | None, kind: str | None
    ) -> dto.ActivityList: ...


class SettingsService(Protocol):
    def get(self) -> dto.Settings: ...

    def update(self, patch: dto.SettingsPatch) -> dto.Settings: ...


class FoldersService(Protocol):
    def browse(self, path: str) -> dto.Folder: ...

    def untracked(self) -> dto.UntrackedList: ...

    def adopt(self, path: str) -> dto.Job: ...

    def delete(self, path: str) -> dto.DeletionResult: ...


class ModelsService(Protocol):
    def create_preview(self, refs: Sequence[str]) -> dto.Preview: ...

    def get_preview(self, preview_id: int) -> dto.Preview: ...

    def add(self, request: dto.AddModelsRequest) -> dto.AddModelsResult: ...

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
    ) -> dto.ModelList: ...

    def detail(self, model_id: int) -> dto.ModelDetail: ...

    def update(self, model_id: int, patch: dto.ModelPatch) -> dto.Model: ...

    def remove(self, model_id: int, delete_files: bool) -> dto.DeletionResult: ...

    def accept_upstream(self, model_id: int) -> dto.Job: ...

    def start_sync(self, model_ids: Sequence[int] | None) -> dto.Job: ...

    def start_rescan(self) -> dto.Job: ...


class FoundFile(dto.File):
    model_id: int
    repo_id: str


class FoundFileList(TypedDict):
    items: list[FoundFile]
    page: int
    page_size: int
    total: int


class FilesService(Protocol):
    def listing(
        self,
        model_id: int,
        *,
        q: str | None,
        category: str | None,
        status: str | None,
        selected: bool | None,
        page: int,
        page_size: int,
    ) -> dto.FileList: ...

    def search(
        self,
        *,
        q: str | None,
        model_id: int | None,
        category: str | None,
        status: str | None,
        on_disk: bool | None,
        page: int,
        page_size: int,
    ) -> FoundFileList:
        """Files of all models, or of one. Every word of `q` must be in "owner/repo/path"."""
        ...

    def read(self, model_id: int, file_id: int, limit: int) -> FileContent:
        """The start of a downloaded file. Raises NotFound if it is not on disk."""
        ...

    def update_selection(self, model_id: int, patch: dto.SelectionPatch) -> None: ...

    def set_category(self, model_id: int, file_id: int, category: str | None) -> dto.File: ...

    def delete(self, model_id: int, request: dto.DeletionRequest) -> dto.DeletionResult: ...

    def resolve(self, model_id: int, request: dto.ResolveRequest) -> None: ...

    def blocks(self, model_id: int) -> dto.BlockRuleList: ...

    def add_block(self, model_id: int, pattern: str) -> dto.BlockRule: ...

    def remove_block(self, model_id: int, block_id: int) -> None: ...


class DownloadsService(Protocol):
    def listing(self, page: int, page_size: int) -> dto.DownloadList: ...

    def act_on_unit(self, unit_id: int, action: str) -> None: ...

    def act_on_model(self, model_id: int, action: str) -> None: ...
