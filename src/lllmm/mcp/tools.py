"""The tools that AI agents can use. Like the API, they only call services.

Nothing here deletes files, changes settings or shows a key or token. Shapes come from
contracts/openapi.json, so that the tools and the API cannot drift apart.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from lllmm import dto
from lllmm.api.status import build_status
from lllmm.api.validator import Contract, Issue, Schema
from lllmm.container import Container
from lllmm.domain import Category, InvalidInput, JobStatus

PREVIEW_WAIT = 10.0
"""Seconds to wait for a lookup, which mostly takes less. After that, the agent asks again."""
MAX_WAITING = 2
"""Calls that may wait at once. Each keeps a server thread that the web page needs too."""

MAX_ID = 2**53 - 1
ID: Schema = {"type": "integer", "minimum": 1, "maximum": MAX_ID}

Arguments = dict[str, Any]


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    title: str
    description: str
    input: Schema
    output: Schema
    run: Callable[[Arguments], object]
    read_only: bool = True
    destructive: bool = False
    open_world: bool = False
    """Reaches Hugging Face, now or in the background."""

    def definition(self) -> dict[str, Any]:
        """As sent in tools/list. Every hint is given, because the defaults assume the worst."""
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "inputSchema": self.input,
            "outputSchema": self.output,
            "annotations": {
                "title": self.title,
                "readOnlyHint": self.read_only,
                "destructiveHint": self.destructive,
                # Doing any of them twice leaves the same result as once.
                "idempotentHint": True,
                "openWorldHint": self.open_world,
            },
        }


class Toolbox:
    """Every tool, with its arguments checked before it runs."""

    def __init__(self, contract: Contract, tools: Iterable[Tool]) -> None:
        self._contract = contract
        self.tools = {tool.name: tool for tool in tools}
        for tool in self.tools.values():
            contract.check_schema(tool.input, f"{tool.name} input")

    def definitions(self) -> list[dict[str, Any]]:
        return [tool.definition() for tool in self.tools.values()]

    def call(self, tool: Tool, arguments: Arguments) -> object:
        issues = self._contract.validate(tool.input, arguments, "arguments")
        if issues:
            raise InvalidInput(_explain(issues))
        defaults = {k: v["default"] for k, v in tool.input["properties"].items() if "default" in v}
        return tool.run({**defaults, **arguments})


def _explain(issues: list[Issue]) -> str:
    return " ".join(f"{i.location.removeprefix('arguments.')} {i.message}." for i in issues[:5])


def _object(properties: dict[str, Schema], required: Iterable[str] = ()) -> Schema:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
        "required": list(required),
    }


def _without(schema: Schema, *names: str) -> Schema:
    return {
        **schema,
        "properties": {k: v for k, v in schema["properties"].items() if k not in names},
        "required": [k for k in schema["required"] if k not in names],
    }


def _paged(item: Schema) -> Schema:
    count: Schema = {"type": "integer", "minimum": 0}
    properties = {"items": {"type": "array", "items": item}, "page": count, "page_size": count, "total": count}
    return _object(properties, properties)


def _paging() -> dict[str, Schema]:
    return {
        "page": {"type": "integer", "minimum": 1, "maximum": 1_000_000, "default": 1},
        "page_size": {"type": "integer", "minimum": 1, "maximum": 100, "default": 25},
    }


def _choose(item: dto.PreviewItem, quants: list[str]) -> list[str] | None:
    """The files to keep for these quants, as the web page ticks them. None: the preview's own choice."""
    labels = {q.upper() for q in quants}
    there = {q["quant"] for q in item["quants"]}
    if unknown := sorted(labels - there):
        raise InvalidInput(
            f"{item['repo_id']} has no {', '.join(unknown)}. Available: {', '.join(sorted(there)) or 'none'}."
        )
    weights: list[dto.PreviewFile] = []
    for label in labels:
        found = [f for f in item["files"] if f["category"] == Category.WEIGHTS and f["quant"] == label]
        # Of several copies, the one that the rules already picked is enough.
        weights += [f for f in found if f["selected"]] or found
    has_table = any(f["has_engram"] for f in weights)
    chosen = {f["path"] for f in weights}
    for f in item["files"]:
        if f["category"] == Category.WEIGHTS:
            continue
        if f["companion"]:
            wanted = not (f["category"] == Category.ENGRAM and has_table)
        else:
            wanted = f["selected"]
        if wanted:
            chosen.add(f["path"])
    if chosen == {f["path"] for f in item["files"] if f["selected"]}:
        # So that the model keeps following the default quants.
        return None
    return sorted(chosen)


def build_tools(app: Container, contract: Contract) -> Toolbox:
    def shape(name: str) -> Schema:
        return contract.inline(contract.schema(name))

    waiting = threading.BoundedSemaphore(MAX_WAITING)

    def preview(preview_id: int, include_files: bool) -> object:
        found = app.models.get_preview(preview_id)
        if include_files:
            return found
        # A repo can have hundreds of files. Most of the time, the quants say enough.
        items = [{k: v for k, v in item.items() if k != "files"} for item in found["items"]]
        return {**found, "items": items}

    def preview_models(a: Arguments) -> object:
        made = app.models.create_preview(a["repos"])
        if waiting.acquire(blocking=False):
            try:
                until = time.monotonic() + PREVIEW_WAIT
                while time.monotonic() < until and app.jobs.get(made["job"]["id"])["status"] in (
                    JobStatus.QUEUED,
                    JobStatus.RUNNING,
                ):
                    time.sleep(0.1)
            finally:
                waiting.release()
        return preview(made["id"], False)

    def add_models(a: Arguments) -> object:
        known = {i["repo_id"]: i for i in app.models.get_preview(a["preview_id"])["items"]}
        items: list[dto.AddModelsRequestItems] = []
        for wanted in a["models"]:
            repo_id = wanted["repo_id"]
            item = known.get(repo_id)
            if item is None:
                raise InvalidInput(
                    f"{repo_id} is not in this preview. Use a repo_id from it, and wait until its job is done."
                )
            if item["already_added"]:
                raise InvalidInput(f"{repo_id} was already added. Use select_files to keep more of it.")
            if "quants" in wanted and "files" in wanted:
                raise InvalidInput(f"Give quants or files for {repo_id}, not both.")
            request: dto.AddModelsRequestItems = {"repo_id": repo_id, "priority": wanted.get("priority", "normal")}
            chosen = _choose(item, wanted["quants"]) if "quants" in wanted else wanted.get("files")
            if chosen is not None:
                request["selected"] = chosen
            items.append(request)
        return app.models.add({"preview_id": a["preview_id"], "items": items})

    def select_files(a: Arguments) -> object:
        model_id = a["model_id"]
        if "quants" not in a and "file_ids" not in a:
            raise InvalidInput("Say which quants or which file_ids to keep.")
        quants = [q.upper() for q in a.get("quants", [])]
        there = {q["quant"] for q in app.models.detail(model_id)["quants"] if q["upstream"]}
        if unknown := sorted(set(quants) - there):
            raise InvalidInput(
                f"This model has no {', '.join(unknown)}. Available: {', '.join(sorted(there)) or 'none'}."
            )
        app.files.update_selection(model_id, {"add_quants": quants, "select_files": a.get("file_ids", [])})
        return app.models.detail(model_id)

    def get_status(a: Arguments) -> object:
        status = build_status(app, login_required=False, logged_in=True)
        return {k: v for k, v in status.items() if k not in ("login_required", "logged_in")}

    def list_downloads(a: Arguments) -> object:
        found = app.downloads.listing(a["page"], a["page_size"])
        items = [
            {**group, "units": [{k: v for k, v in unit.items() if k != "files"} for unit in group["units"]]}
            for group in found["items"]
        ]
        return {**found, "items": items}

    file = shape("File")
    found_file: Schema = {
        **file,
        "properties": {"model_id": ID, "repo_id": {"type": "string"}, **file["properties"]},
        "required": ["model_id", "repo_id", *file["required"]],
    }
    preview_shape = shape("Preview")
    item_shape = preview_shape["properties"]["items"]["items"]
    preview_shape["properties"]["items"]["items"] = {
        **item_shape,
        "required": [name for name in item_shape["required"] if name != "files"],
    }
    group = shape("DownloadGroup")
    group["properties"]["units"]["items"] = _without(group["properties"]["units"]["items"], "files")
    quant_list: Schema = {"type": "array", "items": shape("QuantLabel"), "minItems": 1, "maxItems": 100}

    tools = [
        Tool(
            "search_models",
            "Search mirrored models",
            "Find models that are already mirrored. Returns the sync status, quants and size of each, and "
            "the ID that other tools need. It does not search Hugging Face.",
            _object({
                "query": {"type": "string", "maxLength": 200, "description": "Part of the repo name."},
                "status": shape("ModelStatus"),
                "kind": shape("ModelKind"),
                "priority": shape("Priority"),
                **_paging(),
            }),
            _paged(shape("Model")),
            lambda a: app.models.listing(
                q=a.get("query"), status=a.get("status"), kind=a.get("kind"), priority=a.get("priority"),
                sort="repo_id", order="asc", page=a["page"], page_size=a["page_size"],
            ),
        ),
        Tool(
            "search_files",
            "Search files",
            "Find files of all mirrored models, or of one. Also lists files in those repos that are not "
            "downloaded; set on_disk to true to leave them out.",
            _object({
                "query": {
                    "type": "string",
                    "maxLength": 200,
                    "description": "Words that must all be in owner/repo/path, such as: qwen q4_k_m gguf",
                },
                "model_id": {**ID, "description": "Only this model."},
                "category": shape("Category"),
                "status": shape("FileStatus"),
                "on_disk": {"type": "boolean", "description": "true: only files on disk. false: only others."},
                **_paging(),
            }),
            _paged(found_file),
            lambda a: app.files.search(
                q=a.get("query"), model_id=a.get("model_id"), category=a.get("category"),
                status=a.get("status"), on_disk=a.get("on_disk"), page=a["page"], page_size=a["page_size"],
            ),
        ),
        Tool(
            "get_model",
            "Get model",
            "Get one mirrored model: its status, every quant in the repo with its size and whether it is "
            "kept, and the block list.",
            _object({"model_id": ID}, ["model_id"]),
            shape("ModelDetail"),
            lambda a: app.models.detail(a["model_id"]),
        ),
        Tool(
            "preview_models",
            "Look up new models",
            "Look up Hugging Face repos before adding them. Returns a preview ID, and for each repo its "
            "quants, sizes, problems and what would be downloaded by default. Nothing is added or "
            "downloaded. If the job is still queued or running, call get_preview after a few seconds.",
            _object(
                {
                    "repos": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1, "maxLength": 512},
                        "minItems": 1,
                        "maxItems": 20,
                        "description": "owner/repo names or Hugging Face URLs.",
                    }
                },
                ["repos"],
            ),
            preview_shape,
            preview_models,
            open_world=True,
        ),
        Tool(
            "get_preview",
            "Get preview",
            "Get a preview made with preview_models. Set include_files to see every file, which can be a "
            "long list. It is only needed to choose single files.",
            _object(
                {"preview_id": ID, "include_files": {"type": "boolean", "default": False}}, ["preview_id"]
            ),
            preview_shape,
            lambda a: preview(a["preview_id"], a["include_files"]),
        ),
        Tool(
            "add_models",
            "Add models",
            "Start mirroring repos from a preview. Their files are downloaded in the background and kept in "
            "sync from then on. Files can take hundreds of GB, so compare the sizes in the preview with the "
            "free space and quota first. Downloads that do not fit wait.",
            _object(
                {
                    "preview_id": ID,
                    "models": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 20,
                        "items": _object(
                            {
                                "repo_id": {
                                    "type": "string",
                                    "minLength": 1,
                                    "maxLength": 256,
                                    "description": "As in the preview.",
                                },
                                "priority": {**shape("Priority"), "default": "normal"},
                                "quants": {
                                    **quant_list,
                                    "description": "Keep these quants, with the small files and others that go "
                                    "with them. Leave out to keep what the preview has selected.",
                                },
                                "files": {
                                    "type": "array",
                                    "items": {"type": "string", "minLength": 1, "maxLength": 1024},
                                    "minItems": 1,
                                    "maxItems": 2000,
                                    "description": "Keep exactly these paths, and nothing else. Not with quants.",
                                },
                            },
                            ["repo_id"],
                        ),
                    },
                },
                ["preview_id", "models"],
            ),
            shape("AddModelsResult"),
            add_models,
            read_only=False,
            open_world=True,
        ),
        Tool(
            "select_files",
            "Keep more files of a model",
            "Add quants or single files of a model that is already mirrored. They are downloaded in the "
            "background and kept in sync. What is already kept stays. Blocked files are not downloaded.",
            _object(
                {
                    "model_id": ID,
                    "quants": {**quant_list, "description": "From get_model."},
                    "file_ids": {
                        "type": "array",
                        "items": ID,
                        "minItems": 1,
                        "maxItems": 2000,
                        "description": "From search_files.",
                    },
                },
                ["model_id"],
            ),
            shape("ModelDetail"),
            select_files,
            read_only=False,
            open_world=True,
        ),
        Tool(
            "start_sync",
            "Sync now",
            "Check Hugging Face for changes now, and download files that changed. A file that changed there "
            "replaces the old version here. Returns a job at once: follow it with get_job, then see "
            "list_downloads. Syncs also run on a schedule, so this is only needed to check sooner.",
            _object({
                "model_ids": {
                    "type": "array",
                    "items": ID,
                    "minItems": 1,
                    "maxItems": 1000,
                    "description": "Leave out to check all models.",
                }
            }),
            shape("Job"),
            lambda a: app.models.start_sync(a.get("model_ids")),
            read_only=False,
            destructive=True,
            open_world=True,
        ),
        Tool(
            "get_job",
            "Get job",
            "Get the progress of a job, such as a sync. Wait a few seconds between calls.",
            _object({"job_id": ID}, ["job_id"]),
            shape("Job"),
            lambda a: app.jobs.get(a["job_id"]),
        ),
        Tool(
            "list_downloads",
            "List downloads",
            "List running, waiting, paused and failed downloads by model, with progress and reasons.",
            _object(_paging()),
            _paged(group),
            list_downloads,
        ),
        Tool(
            "list_activity",
            "List activity",
            "List what happened, newest first: models added, files updated, files removed on Hugging Face, "
            "errors.",
            _object({"model_id": ID, "level": shape("Level"), "kind": shape("ActivityKind"), **_paging()}),
            _paged(shape("Activity")),
            lambda a: app.activity.listing(
                a["page"], a["page_size"], a.get("model_id"), a.get("level"), a.get("kind")
            ),
        ),
        Tool(
            "get_status",
            "Get status",
            "Get free space, quota, download speed, and any problem that holds up syncs or downloads.",
            _object({}),
            _without(shape("Status"), "login_required", "logged_in"),
            get_status,
        ),
    ]  # fmt: skip
    return Toolbox(contract, tools)
