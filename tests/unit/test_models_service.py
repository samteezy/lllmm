"""Previews, adding, removing, accepting a replaced repo."""

from __future__ import annotations

from typing import Any

import pytest

from lllmm import dto
from lllmm.container import Container
from lllmm.domain import Conflict, InvalidInput, NotFound, RateLimited
from tests.support.dummy import DummyProvider
from tests.support.waiting import eventually
from tests.unit.test_sync import GGUF, REPO, World, blob, world

__all__ = ["world"]

TWO = {
    "a-Q4_K_M.gguf": blob("a4"), "a-Q8_0.gguf": blob("a8", 5000), "b-Q2.gguf": blob("b2"),
    "c-Q2.gguf": blob("c2"), "README.md": b"x",
}  # fmt: skip


@pytest.fixture
def running(world: World) -> World:
    world.app.runner.start()
    return world


def finished(app: Container, job: dto.Job) -> dto.Job:
    eventually(lambda: app.jobs.get(job["id"])["status"] in ("done", "failed"))
    return app.jobs.get(job["id"])


def preview(world: World, *refs: str) -> dto.Preview:
    first = world.app.models.create_preview(list(refs))
    assert finished(world.app, first["job"])["status"] == "done"
    return world.app.models.get_preview(first["id"])


def add(world: World, shown: dto.Preview, **item: Any) -> dto.AddModelsResult:
    repo_id = shown["items"][0]["repo_id"]
    assert repo_id is not None
    return world.app.models.add({"preview_id": shown["id"], "items": [{"repo_id": repo_id, **item}]})


def test_preview_shows_what_would_be_downloaded(running: World) -> None:
    running.push(REPO, TWO)
    shown = preview(running, REPO, f" {REPO}", f"huggingface://{REPO}", "not a repo", "no/where")
    good, wrong, missing = shown["items"]
    assert good["repo_id"] == REPO and good["kind"] == "gguf" and not good["already_added"]
    assert good["selected_bytes"] == shown["selected_bytes"] == 3001
    assert {q["quant"]: (q["size"], q["selected"]) for q in good["quants"]} == {
        "Q4_K_M": (3000, True), "Q8_0": (5000, False), "Q2": (6000, False),
    }  # fmt: skip
    assert "_source" not in good
    assert wrong["repo_id"] is None and wrong["problem"] is not None and wrong["problem"]["code"] == "invalid_ref"
    assert missing["problem"] is not None and missing["problem"]["code"] == "repo_not_found"


def test_copies_of_a_quant_show_the_size_that_downloads(running: World) -> None:
    running.push(REPO, {"m-Q4_K_M.gguf": blob("a"), "Q4_K_M/m-Q4_K_M.gguf": blob("a")})
    [item] = preview(running, REPO)["items"]
    assert item["quants"] == [{"quant": "Q4_K_M", "size": 3000, "selected": True}]


def test_preview_says_which_files_hold_the_engram(running: World) -> None:
    running.push(REPO, {
        "m-Q4_K_M-00001-of-00002.gguf": blob("a"), "m-Q4_K_M-00002-of-00002.gguf": blob("s", 400),
        "m-Q8_0-00001-of-00002.gguf": blob("a"), "m-Q8_0-00002-of-00002.gguf": blob("l", 800),
        "engram/m-engram-IQ4_NL.gguf_file": blob("s", 400), "engram/m-engram-Q8_0.gguf_file": blob("l", 800),
    })  # fmt: skip
    [item] = preview(running, REPO)["items"]
    table = "engram/m-engram-Q8_0.gguf_file"
    assert [f["path"] for f in item["files"] if f["has_engram"]] == ["m-Q8_0-00002-of-00002.gguf"]
    assert [f["path"] for f in item["files"] if f["companion"]] == [table]
    assert table in {f["path"] for f in item["files"] if f["selected"]}


def test_a_rate_limit_marks_the_lines_and_pauses_the_source(running: World) -> None:
    running.push(REPO, GGUF)
    running.source.errors = [RateLimited("The source asked to slow down.", retry_after=60)]
    first, second = preview(running, REPO, "acme/other")["items"]
    for item in (first, second):
        assert item["problem"] is not None and item["problem"]["code"] == "rate_limited"
    assert running.app.gate.remaining("huggingface") > 0
    assert len(running.source.calls) == 1


def test_any_source_may_understand_a_name(running: World) -> None:
    other = DummyProvider("other")
    other.put("acme/thing", {"t-Q4_K_M.gguf": blob("t")})
    providers = running.app.models._providers  # pyright: ignore[reportPrivateUsage,reportAttributeAccessIssue]
    providers["other"] = other
    shown = preview(running, "other://acme/thing")
    assert add(running, shown)["items"][0]["provider"] == "other"


def test_add_uses_the_preview_and_is_repeatable(running: World) -> None:
    running.push(REPO, GGUF)
    shown = preview(running, REPO)
    running.source.calls.clear()
    first = add(running, shown, priority="high")
    assert running.source.calls == []
    [model] = first["items"]
    assert model["priority"] == "high" and model["status"] == "queued"
    assert model["next_check_at"] is not None
    assert add(running, shown)["items"][0]["id"] == model["id"]
    assert preview(running, REPO)["items"][0]["already_added"]
    assert preview(running, REPO)["selected_bytes"] == 0
    assert running.activity("model_added") == ["Added."]


def test_a_whole_quant_becomes_a_quant_choice(running: World) -> None:
    running.push(REPO, TWO)
    shown = preview(running, REPO)
    [model] = add(running, shown, selected=["a-Q8_0.gguf", "b-Q2.gguf", "README.md"])["items"]
    detail = running.app.models.detail(model["id"])
    assert detail["wanted_quants"] == [["Q8_0"]]
    files = {r["path"]: (r["selected"], r["override"]) for r in running.db.all("SELECT * FROM files")}
    assert files == {
        "a-Q4_K_M.gguf": (0, None), "a-Q8_0.gguf": (1, None), "b-Q2.gguf": (1, 1),
        "c-Q2.gguf": (0, None), "README.md": (1, None),
    }  # fmt: skip
    # A later version with another name still follows the choice.
    running.push(REPO, {**TWO, "a-v2-Q8_0.gguf": blob("v2")})
    running.sync()
    assert running.file(model["id"], "a-Q4_K_M.gguf")["selected"] == 0


def test_unticking_and_ticking_single_files(running: World) -> None:
    running.push(REPO, GGUF)
    shown = preview(running, REPO)
    [model] = add(running, shown, selected=["m-Q4_K_M.gguf"])["items"]
    assert running.file(model["id"], "README.md")["override"] == 0
    assert running.units() == {"Q4_K_M": ["m-Q4_K_M.gguf"]}


def test_add_checks_everything_first(running: World) -> None:
    running.push(REPO, GGUF)
    shown = preview(running, REPO)
    with pytest.raises(InvalidInput, match="not in this preview"):
        running.app.models.add({"preview_id": shown["id"], "items": [{"repo_id": REPO}, {"repo_id": "x/y"}]})
    with pytest.raises(InvalidInput, match="has no file"):
        add(running, shown, selected=["nope"])
    assert running.db.scalar("SELECT count(*) FROM models") == 0
    with pytest.raises(NotFound):
        running.app.models.get_preview(999)


def test_one_repo_that_fails_does_not_undo_the_others(
    running: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lllmm.services import models as service

    running.push(REPO, GGUF)
    running.push("acme/other", GGUF)
    shown = preview(running, REPO, "acme/other")
    create = service.create_model

    def sometimes(db: Any, settings: Any, provider: str, info: Any, *rest: Any) -> int:
        if info.repo_id == "acme/other":
            raise Conflict("No room.")
        return create(db, settings, provider, info, *rest)

    monkeypatch.setattr(service, "create_model", sometimes)
    with pytest.raises(Conflict, match="Added 1. Could not add acme/other: No room."):
        running.app.models.add(
            {"preview_id": shown["id"], "items": [{"repo_id": REPO}, {"repo_id": "acme/other"}]}
        )
    assert running.db.scalar("SELECT count(*) FROM models") == 1


def test_gated_models_are_added_as_gated(running: World) -> None:
    running.push(REPO, GGUF, gated=True)
    info, files = running.source.repos[REPO]
    hidden = {p: type(f)(p, f.size, type(f.hash)(f.hash.algo, "")) for p, f in files.items()}
    running.source.repos[REPO] = (info, hidden)
    [model] = add(running, preview(running, REPO))["items"]
    assert model["status"] == "gated"
    assert running.units() == {}


def test_priority_and_detail(world: World) -> None:
    model_id = world.add(REPO, {**GGUF, "Q4_K_M/m-Q4_K_M.gguf": GGUF["m-Q4_K_M.gguf"]})
    assert world.app.models.update(model_id, {"priority": "low"})["priority"] == "low"  # type: ignore[typeddict-item]
    world.download()
    [quant] = world.app.models.detail(model_id)["quants"]
    assert (quant["size"], quant["local_bytes"], quant["files"]) == (3000, 3000, 2)


def test_remove_deletes_only_what_the_app_recorded(world: World) -> None:
    world.write("mmproj-F16.gguf", b"not ours")
    model_id = world.add(REPO, GGUF)
    world.download()
    world.write("notes.txt", b"mine")
    assert world.app.models.remove(model_id, True) == {"deleted_files": 2, "freed_bytes": 3005}
    assert set(world.disk()) == {"mmproj-F16.gguf", "notes.txt"}
    assert world.db.scalar("SELECT count(*) FROM units") == 0
    with pytest.raises(NotFound):
        world.app.models.remove(model_id, True)


def test_remove_keeps_files_unless_asked(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()
    assert world.app.models.remove(model_id, False) == {"deleted_files": 0, "freed_bytes": 0}
    assert set(world.disk()) == set(GGUF)


def test_remove_reports_what_could_not_be_deleted(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    model_id = world.add(REPO, GGUF)
    world.download()

    def refuse(*_: object) -> int:
        raise OSError(13, "Denied")

    monkeypatch.setattr(world.app.storage, "delete", refuse)
    assert world.app.models.remove(model_id, True)["deleted_files"] == 0
    assert "3 could not be deleted." in world.activity("model_removed")[0]


def test_accepting_a_replaced_repo(running: World) -> None:
    model_id = running.add(REPO, GGUF)
    running.download()
    with pytest.raises(Conflict, match="not been replaced"):
        running.app.models.accept_upstream(model_id)
    theirs = {"m-Q4_K_M.gguf": blob("theirs"), "new.md": b"n"}
    running.push(REPO, theirs, upstream_id="someone-else")
    running.sync()
    assert finished(running.app, running.app.models.accept_upstream(model_id))["status"] == "done"
    assert running.units() == {"Config and small files": ["new.md"], "Q4_K_M": ["m-Q4_K_M.gguf"]}
    running.download()
    assert running.disk() == {**GGUF, **theirs}


def test_sync_and_rescan_are_jobs(running: World) -> None:
    model_id = running.add(REPO, GGUF)
    models = running.app.models
    assert finished(running.app, models.start_sync([model_id, model_id]))["status"] == "done"
    assert finished(running.app, models.start_sync(None))["status"] == "done"
    assert finished(running.app, models.start_rescan())["status"] == "done"
    with pytest.raises(NotFound):
        models.start_sync([999])


def test_a_new_token_syncs_the_gated_models(world: World) -> None:
    model_id = world.add(REPO, GGUF)
    world.db.execute("UPDATE models SET upstream_state = 'gated'")
    world.app.settings.update({"hf_token": "hf_test"})
    assert world.db.scalar("SELECT dedupe_key FROM jobs WHERE kind = 'sync'") == f"sync:{model_id}"
