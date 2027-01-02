"""The main flows in a real browser, against the real app with the dummy source.

The download workers are not started: nothing here may reach the network.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
from datetime import datetime, timedelta
import threading
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any
from wsgiref.types import StartResponse, WSGIApplication, WSGIEnvironment

import pytest
from playwright.sync_api import Browser, ConsoleMessage, Locator, Page, Route, expect, sync_playwright
from werkzeug.serving import BaseWSGIServer, WSGIRequestHandler, make_server

from lllmm.container import Container
from lllmm.web.app import create_app
from tests.support.seed import seed
from tests.support.waiting import eventually

pytestmark = pytest.mark.browser

Serve = Callable[[Container], str]


class Quiet(WSGIRequestHandler):
    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        pass


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    # Some machines ship a Chromium that is not the build this Playwright asks for.
    preinstalled = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "/nowhere")) / "chromium"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=preinstalled if preinstalled.is_file() else None
        )
        yield browser
        browser.close()


@pytest.fixture
def page(browser: Browser) -> Iterator[Page]:
    context = browser.new_context(viewport={"width": 1280, "height": 900})
    page = context.new_page()
    problems: list[str] = []

    def console(message: ConsoleMessage) -> None:
        # A refused request is logged by the browser itself; the tests provoke some on purpose.
        if message.type == "error" and "Failed to load resource" not in message.text:
            problems.append(message.text)

    page.on("console", console)
    page.on("pageerror", lambda error: problems.append(str(error)))
    yield page
    context.close()
    # Includes anything the Content-Security-Policy blocked.
    assert problems == []


class Counted:
    """Knows when no request is being handled any more."""

    def __init__(self, app: WSGIApplication) -> None:
        self.app = app
        self.running = 0
        self.lock = threading.Lock()

    def __call__(self, environ: WSGIEnvironment, start_response: StartResponse) -> Iterable[bytes]:
        with self.lock:
            self.running += 1
        try:
            return list(self.app(environ, start_response))
        finally:
            with self.lock:
                self.running -= 1


@pytest.fixture
def serve(page: Page, make_app: Callable[[], Container]) -> Iterator[Serve]:
    # Depending on both makes this stop first: before the database closes under a request.
    servers: list[tuple[BaseWSGIServer, Counted]] = []

    def start(app: Container) -> str:
        app.runner.start()
        counted = Counted(create_app(app))
        server = make_server("127.0.0.1", 0, counted, threaded=True, request_handler=Quiet)
        threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
        servers.append((server, counted))
        return f"http://127.0.0.1:{server.server_port}"

    yield start
    page.goto("about:blank")
    for server, counted in servers:
        server.shutdown()
        server.server_close()
        eventually(lambda: counted.running == 0)


@pytest.fixture
def seeded(app: Container) -> Container:
    seed(app, 120)
    return app


def toast(page: Page, text: str) -> None:
    expect(page.locator("#toast")).to_contain_text(text)


def model_id(app: Container, where: str = "repo_id = 'AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF'") -> int:
    return app.db.scalar(f"SELECT id FROM models WHERE {where}")


def test_setup(page: Page, serve: Serve, make_app: Callable[[], Container]) -> None:
    app = make_app()
    url = serve(app)
    page.goto(url)
    expect(page).to_have_url(url + "/setup")
    share = str(app.config.share)
    expect(page.locator("[data-folder-name]")).to_have_text(share)

    page.get_by_role("button", name="Use a subfolder").click()
    dialog = page.get_by_role("dialog", name="Choose a folder")
    expect(dialog.get_by_text("No subfolders here.")).to_have_count(0)
    dialog.get_by_role("button", name="llm").click()
    expect(dialog.locator("[data-folder-path]")).to_have_text(share + "/llm")
    expect(dialog.get_by_text("No subfolders here.")).to_be_visible()
    dialog.get_by_role("button", name="Up one level").click()
    expect(dialog.locator("[data-folder-path]")).to_have_text(share)
    dialog.get_by_role("button", name="llm").click()
    expect(dialog.locator("[data-folder-path]")).to_have_text(share + "/llm")
    dialog.get_by_role("button", name="Use this folder").click()
    expect(page.locator("[data-folder-name]")).to_have_text(share + "/llm")

    page.get_by_role("button", name="Add a row").click()
    page.get_by_label("Row 2, 1st choice", exact=True).select_option("Q8_0")
    page.get_by_label("Vision (mmproj), 1st choice", exact=True).select_option("F32")
    page.get_by_label("Engram, 1st choice", exact=True).select_option("BF16")
    page.get_by_label("Engram, 2nd choice", exact=True).select_option("None")
    page.get_by_label("No limit").uncheck()
    page.get_by_role("button", name="Finish setup").click()
    expect(page.locator("form .error")).to_contain_text("Enter a quota")
    page.get_by_label("Quota in GB").fill("500")
    page.get_by_role("button", name="Finish setup").click()
    expect(page).to_have_url(url + "/models")
    settings = app.settings.get()
    assert settings["setup_complete"] and settings["folder"] == "llm"
    assert settings["default_quants"] == [["UD-Q4_K_XL", "Q4_K_M", "Q4_K_S"], ["Q8_0"]]
    assert settings["mmproj_preference"] == ["F32", "BF16", "Q8_0"]
    assert settings["draft_preference"] == ["Q8_0", "BF16", "F16"]
    assert settings["engram_preference"] == ["BF16"]
    assert settings["quota_bytes"] == 500 * 10**9


def test_setup_without_changes(page: Page, serve: Serve, make_app: Callable[[], Container]) -> None:
    app = make_app()
    url = serve(app)
    page.goto(url)
    page.get_by_role("button", name="Finish setup").click()
    expect(page).to_have_url(url + "/models")
    assert app.settings.get()["folder"] == ""
    page.goto(url + "/settings")
    expect(page.locator("[data-folder-name]")).to_have_text(str(app.config.share))


def test_add_with_preview(page: Page, serve: Serve, app: Container) -> None:
    url = serve(app)
    page.goto(url + "/models")
    box = page.get_by_label("Add models")
    box.fill("unsloth/gemma-3-4b-it-GGUF\n\nnobody/nothing\n")
    page.get_by_role("button", name="Preview").click()
    preview = page.locator("#preview")
    expect(preview).to_contain_text("Not found")
    expect(page).to_have_url(re.compile(r"preview=\d+"))
    total = preview.locator("[data-total]")
    expect(total).to_have_text("3.3 GB")

    # A reload keeps the preview.
    page.reload()
    expect(total).to_have_text("3.3 GB")

    preview.get_by_label("Q8_0 4.1 GB").check()
    expect(total).to_have_text("7.5 GB")
    preview.get_by_text("Single files").click()
    preview.get_by_label("gemma-3-4b-it-Q4_K_M.gguf").uncheck()
    expect(preview.get_by_label("Q4_K_M 2.5 GB")).not_to_be_checked()
    expect(total).to_have_text("5.0 GB")
    preview.get_by_label("Add this model").uncheck()
    expect(preview.get_by_role("button", name="Download")).to_be_disabled()
    preview.get_by_label("Add this model").check()
    preview.get_by_label("Priority").select_option("high")

    preview.get_by_role("button", name="Download").click()
    toast(page, "Added 1 model.")
    expect(preview).to_be_empty()
    expect(page.locator("#models tbody tr")).to_have_count(1)
    expect(page).to_have_url(url + "/models")
    added = app.models.detail(app.db.scalar("SELECT id FROM models"))
    assert added["model"]["priority"] == "high"
    assert added["model"]["quants"] == ["Q8_0"]


def test_ticking_a_quant_brings_the_vision_file(page: Page, serve: Serve, app: Container) -> None:
    app.settings.update({"default_quants": [["Q1_NONE"]]})
    page.goto(serve(app) + "/models")
    page.get_by_label("Add models").fill("unsloth/gemma-3-4b-it-GGUF")
    page.get_by_role("button", name="Preview").click()
    preview = page.locator("#preview")
    preview.get_by_text("Single files").click()
    vision = preview.get_by_label("mmproj-F16.gguf", exact=True)
    expect(vision).not_to_be_checked()
    quant = preview.get_by_label("Q8_0 4.1 GB")
    quant.check()
    expect(vision).to_be_checked()
    quant.uncheck()
    expect(vision).not_to_be_checked()
    preview.get_by_label("gemma-3-4b-it-Q4_K_M.gguf").check()
    expect(vision).to_be_checked()
    # Unticked by hand, it stays that way when another quant is added.
    vision.uncheck()
    quant.check()
    expect(vision).not_to_be_checked()
    vision.check()
    preview.get_by_role("button", name="Download").click()
    toast(page, "Added 1 model.")
    rows = app.db.all("SELECT path FROM files WHERE selected AND category IN ('weights', 'mmproj') ORDER BY path")
    assert [r["path"] for r in rows] == [
        "gemma-3-4b-it-Q4_K_M.gguf", "gemma-3-4b-it-Q8_0.gguf", "mmproj-F16.gguf",
    ]  # fmt: skip


def test_the_engram_file_follows_the_quants(page: Page, serve: Serve, app: Container) -> None:
    app.settings.update({"default_quants": [["UD-Q4_K_XL"]]})
    page.goto(serve(app) + "/models")
    page.get_by_label("Add models").fill("unsloth/Qwen4-35B-A3B-GGUF")
    page.get_by_role("button", name="Preview").click()
    preview = page.locator("#preview")
    preview.get_by_text("Single files").click()
    table = preview.get_by_label("engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file", exact=True)
    expect(table).to_be_checked()
    small = preview.locator("[data-quant-pick][value='UD-Q4_K_XL']")
    large = preview.locator("[data-quant-pick][value='UD-Q6_K']")
    # This quant brings the same table.
    large.check()
    expect(table).not_to_be_checked()
    small.uncheck()
    expect(table).not_to_be_checked()
    small.check()
    large.uncheck()
    expect(table).to_be_checked()
    small.uncheck()
    expect(table).not_to_be_checked()
    large.check()
    preview.get_by_role("button", name="Download").click()
    toast(page, "Added 1 model.")
    # The page chose what the server would have, so no file is pinned by hand.
    assert app.db.scalar("SELECT count(*) FROM files WHERE override IS NOT NULL") == 0


def test_defaults_need_one_paste_and_two_clicks(page: Page, serve: Serve, app: Container) -> None:
    page.goto(serve(app) + "/models")
    page.get_by_label("Add models").fill("unsloth/gemma-3-4b-it-GGUF")
    page.get_by_role("button", name="Preview").click()
    page.get_by_role("button", name="Download").click()
    toast(page, "Added 1 model.")
    # Nothing was changed, so no file is pinned by hand.
    assert app.db.scalar("SELECT count(*) FROM files WHERE override IS NOT NULL") == 0


def test_preview_can_be_discarded_and_errors_are_shown(page: Page, serve: Serve, app: Container) -> None:
    url = serve(app)
    page.goto(url + "/models")
    page.get_by_label("Add models").fill("x" * 600)
    page.get_by_role("button", name="Preview").click()
    expect(page.locator("form[data-form=preview] .error")).to_contain_text("at most 512")
    page.get_by_label("Add models").fill("nobody/nothing")
    page.get_by_role("button", name="Preview").click()
    expect(page.locator("#preview")).to_contain_text("nothing new to add")
    page.get_by_role("button", name="Discard").click()
    expect(page.locator("#preview")).to_be_empty()
    expect(page).to_have_url(url + "/models")


def test_search_filter_sort_and_page(page: Page, serve: Serve, seeded: Container) -> None:
    url = serve(seeded)
    page.goto(url + "/models")
    rows = page.locator("#models tbody tr")
    expect(rows).to_have_count(50)
    page.get_by_role("link", name="Next").click()
    expect(page).to_have_url(url + "/models?page=2")
    expect(page.locator(".pager")).to_contain_text("51–100 of 120")
    page.get_by_role("link", name="25", exact=True).click()
    expect(rows).to_have_count(25)

    page.get_by_label("Search").fill("goliath")
    page.get_by_label("Search").press("Enter")
    expect(page).to_have_url(url + "/models?q=goliath&sort=repo_id&order=asc&page_size=25")
    expect(rows.first).to_contain_text("goliath")
    page.locator("select[name=priority]").select_option("normal")
    expect(page).to_have_url(re.compile("priority=normal"))
    page.locator("thead").get_by_role("link", name="On disk").click()
    expect(page).to_have_url(re.compile("sort=local_bytes"))
    page.go_back()
    expect(page).to_have_url(re.compile("sort=repo_id"))
    expect(page.get_by_label("Search")).to_have_value("goliath")
    page.get_by_role("link", name="Clear filters").first.click()
    expect(page).to_have_url(url + "/models")


def test_live_updates_keep_what_the_user_was_doing(page: Page, serve: Serve, seeded: Container) -> None:
    page.goto(serve(seeded) + "/models")
    rows = page.locator("#models tbody tr")
    box = rows.nth(30).locator("[data-pick]")
    box.check()
    box.focus()
    first = rows.nth(0).locator("th a").inner_text()
    assert page.evaluate("window.scrollY") > 0
    where = box.bounding_box()
    seeded.db.execute(
        "UPDATE models SET reason_code = 'x', reason_text = 'Changed meanwhile.' WHERE repo_id = ?", (first,)
    )
    # No reload: the page polls on its own while downloads are open.
    expect(rows.nth(0)).to_contain_text("Changed meanwhile.", timeout=8000)
    expect(box).to_be_checked()
    expect(box).to_be_focused()
    # The new line above pushes nothing the user is looking at.
    after = box.bounding_box()
    assert after and where and abs(after["y"] - where["y"]) < 2
    expect(page.get_by_role("button", name="Sync selected (1)")).to_be_enabled()


def test_sync_buttons(page: Page, serve: Serve, app: Container) -> None:
    seed(app, 3)
    page.goto(serve(app) + "/models")
    page.get_by_label("Select all on this page").check()
    page.get_by_role("button", name="Sync selected (3)").click()
    toast(page, "Sync")
    page.get_by_role("button", name="Sync all").click()
    toast(page, "Sync")
    eventually(lambda: app.db.scalar("SELECT count(*) FROM jobs WHERE kind = 'sync'") >= 2)


def test_change_quants_and_priority(page: Page, serve: Serve, seeded: Container) -> None:
    number = model_id(seeded)
    page.goto(f"{serve(seeded)}/models/{number}")
    page.get_by_label("Keep Q6_K", exact=True).check()
    eventually(lambda: ["Q6_K"] in seeded.models.detail(number)["wanted_quants"])
    expect(page.get_by_label("Keep LFM2.5-24B-A2B-Uncensored-AD-Q6_K.gguf")).to_be_checked()
    page.get_by_label("Keep Q6_K", exact=True).uncheck()
    eventually(lambda: ["Q6_K"] not in seeded.models.detail(number)["wanted_quants"])

    page.get_by_label("Keep README.md").uncheck()
    eventually(lambda: seeded.db.scalar(
        "SELECT selected FROM files WHERE model_id = ? AND path = 'README.md'", (number,)) == 0)
    page.get_by_label("Type of LICENSE").select_option("other")
    eventually(lambda: seeded.db.scalar(
        "SELECT category FROM files WHERE model_id = ? AND path = 'LICENSE'", (number,)) == "other")

    page.get_by_label("Priority").select_option("high")
    eventually(lambda: seeded.models.detail(number)["model"]["priority"] == "high")


def test_a_refused_change_is_put_back(page: Page, serve: Serve, seeded: Container) -> None:
    number = model_id(seeded)
    page.goto(f"{serve(seeded)}/models/{number}")
    page.route(
        "**/api/v1/models/*",
        lambda route: route.fulfill(
            status=409, json={"error": {"code": "conflict", "message": "Not now.", "details": []}}
        ),
    )
    priority = page.get_by_label("Priority")
    before = priority.input_value()
    priority.select_option("low" if before != "low" else "high")
    toast(page, "Not now.")
    expect(priority).to_have_value(before)


def test_delete(page: Page, serve: Serve, seeded: Container) -> None:
    number = model_id(seeded)
    url = serve(seeded)
    page.goto(f"{url}/models/{number}")

    page.locator("#quants tr", has_text="Q4_K_M").get_by_role("button", name="Delete").click()
    dialog = page.get_by_role("dialog", name="Delete Q4_K_M?")
    expect(dialog).to_contain_text("Frees 15.4 GB")
    expect(dialog.get_by_label("Don't download these files again")).not_to_be_checked()
    with page.expect_request("**/deletions") as sent:
        dialog.get_by_role("button", name="Delete").click()
    assert json.loads(sent.value.post_data or "") == {"quant": "Q4_K_M", "block": False}
    expect(dialog).to_be_hidden()

    row = page.locator("#files tr", has_text="README.md")
    row.get_by_role("button", name="Delete").click()
    dialog = page.get_by_role("dialog", name="Delete file?")
    expect(dialog.get_by_label("Don't download again")).to_be_checked()
    dialog.get_by_role("button", name="Cancel").click()
    expect(dialog).to_be_hidden()
    row.get_by_role("button", name="Delete").click()
    with page.expect_request("**/deletions") as sent:
        dialog.get_by_role("button", name="Delete").click()
    body = json.loads(sent.value.post_data or "")
    assert body["block"] is True and len(body["file_ids"]) == 1
    expect(row.get_by_role("button", name="Delete")).to_have_count(0)

    page.get_by_role("button", name="Remove model").click()
    dialog = page.get_by_role("dialog", name="Remove model?")
    expect(dialog.get_by_label("Also delete files")).not_to_be_checked()
    dialog.get_by_label("Also delete files").check()
    with page.expect_request("**delete_files=true"):
        dialog.get_by_role("button", name="Remove model").click()
    expect(page).to_have_url(url + "/models")
    assert seeded.db.scalar("SELECT count(*) FROM models WHERE id = ?", (number,)) == 0


def test_block(page: Page, serve: Serve, seeded: Container) -> None:
    number = model_id(seeded)
    page.goto(f"{serve(seeded)}/models/{number}")
    page.get_by_label("Block a path or pattern").fill("btn_*")
    page.locator("form[data-form=block]").get_by_role("button", name="Add").click()
    expect(page.locator("#blocks li")).to_have_text(re.compile("btn_"))
    expect(page.locator("#files tr", has_text="btn_atomic.png")).to_contain_text("Blocked")
    expect(page.get_by_label("Keep btn_atomic.png")).to_be_disabled()
    page.get_by_label("Block a path or pattern").fill("btn_*")
    page.locator("form[data-form=block]").get_by_role("button", name="Add").click()
    expect(page.locator("form[data-form=block] .error")).to_contain_text("already")
    page.get_by_role("button", name="Remove btn_* from the block list").click()
    expect(page.locator("#blocks")).to_contain_text("Nothing is blocked")

    page.locator("#files tr", has_text="btn_github.png").get_by_role("button", name="Block").click()
    expect(page.locator("#blocks li")).to_have_text(re.compile("btn_github.png"))


def models_with(app: Container, status: str) -> list[int]:
    return [r["id"] for r in app.db.all("SELECT id FROM models WHERE status = ? ORDER BY id", (status,))]


def questioned(app: Container, number: int, state: str) -> Any:
    return app.db.one(
        "SELECT f.id, f.path, m.repo_id FROM files f JOIN models m ON m.id = f.model_id "
        "WHERE m.id = ? AND f.local_state = ?", (number, state)
    )


def test_missing_files(page: Page, serve: Serve, seeded: Container) -> None:
    url = serve(seeded)
    again, block = models_with(seeded, "missing_local")[:2]
    file = questioned(seeded, again, "missing")
    page.goto(f"{url}/models/{again}")
    page.locator(".attention").get_by_role("button", name="Download again").click()
    expect(page.locator(".attention")).to_have_count(0)
    eventually(lambda: seeded.db.scalar(
        "SELECT count(*) FROM unit_files f JOIN units u ON u.id = f.unit_id WHERE u.model_id = ? "
        "AND f.path = ? AND u.status = 'queued'", (again, file["path"])) == 1)

    file = questioned(seeded, block, "missing")
    page.goto(f"{url}/models/{block}")
    page.locator(".attention").get_by_role("button", name="Block").click()
    toast(page, "Added to the block list.")
    expect(page.locator("#blocks li")).to_contain_text(file["path"])
    expect(page.locator(".attention")).to_have_count(0)


def test_conflicts(page: Page, serve: Serve, seeded: Container) -> None:
    url = serve(seeded)
    keep, overwrite = models_with(seeded, "conflict")[:2]
    mine: list[Path] = []
    for number in (keep, overwrite):
        file = questioned(seeded, number, "conflict")
        path = seeded.storage.file_path("huggingface", file["repo_id"], file["path"])
        path.parent.mkdir(parents=True)
        path.write_text("my own version")
        mine.append(path)

    page.goto(f"{url}/models/{keep}")
    page.locator(".attention").get_by_role("button", name="Keep mine").click()
    expect(page.locator(".attention")).to_have_count(0)
    assert questioned(seeded, keep, "conflict") is None

    page.goto(f"{url}/models/{overwrite}")
    page.locator(".attention").get_by_role("button", name="Download upstream version").click()
    page.get_by_role("dialog").get_by_role("button", name="Overwrite").click()
    expect(page.locator(".attention")).to_have_count(0)
    eventually(lambda: seeded.db.scalar(
        "SELECT count(*) FROM units WHERE model_id = ? AND status = 'queued'", (overwrite,)) >= 1)
    # Nothing is overwritten before the new version is here and verified.
    assert [p.read_text() for p in mine] == ["my own version"] * 2


def test_replaced_repo(page: Page, serve: Serve, seeded: Container) -> None:
    page.goto(f"{serve(seeded)}/models/{models_with(seeded, 'replaced_upstream')[0]}")
    page.get_by_role("button", name="Accept the new repo").click()
    with page.expect_request("**/accept-upstream"):
        page.get_by_role("dialog").get_by_role("button", name="Accept").click()
    toast(page, "Sync")


def test_download_actions(page: Page, serve: Serve, seeded: Container) -> None:
    page.goto(serve(seeded) + "/downloads")
    group = page.locator(".group").first
    expect(group).to_be_visible()
    unit = group.locator("tbody tr").first
    unit.locator("summary").click()
    page.evaluate("refresh()")
    expect(unit.locator("details")).to_have_attribute("open", "")
    with page.expect_request("**/downloads/actions") as sent:
        group.get_by_role("button", name="Move to top").click()
    assert json.loads(sent.value.post_data or "") == {"action": "move_to_top"}
    unit.get_by_role("button", name="Cancel").click()
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("partial download is removed")
    with page.expect_request("**/actions"):
        dialog.get_by_role("button", name="Cancel download").click()
    expect(dialog).to_be_hidden()
    page.locator(".group").first.get_by_role("button", name="Cancel all").click()
    with page.expect_request("**/downloads/actions"):
        page.get_by_role("dialog").get_by_role("button", name="Cancel downloads").click()


def test_settings(page: Page, serve: Serve, app: Container) -> None:
    (app.config.share / "other").mkdir()
    page.goto(serve(app) + "/settings")

    limits = page.locator("form[data-form=limits]")
    page.get_by_label("Parallel downloads").fill("5")
    page.get_by_label("Quota in GB").fill("1500")
    limits.get_by_role("button", name="Save").click()
    toast(page, "Saved.")
    assert app.settings.get()["parallel_downloads"] == 5
    assert app.settings.get()["quota_bytes"] == 1500 * 10**9

    defaults = page.locator("form[data-form=defaults]")

    def choice(name: str) -> Locator:
        return defaults.get_by_label(name, exact=True)

    expect(choice("Row 1, 1st choice")).to_have_value("Q4_K_M")
    for _ in range(3):
        defaults.get_by_role("button", name="Add a row").click()
    choice("Row 2, 1st choice").select_option("Q8_0")
    defaults.get_by_role("button", name="Remove row 1").click()
    # The other rows are numbered again.
    expect(defaults.locator("[data-row-number]")).to_have_text(["1", "2", "3"])
    expect(choice("Row 1, 1st choice")).to_have_value("Q8_0")
    choice("Row 2, 1st choice").select_option("Q6_K")
    choice("Row 2, 3rd choice").select_option("Other…")
    other = choice("Row 2, 3rd choice, other quant")
    other.fill("not a quant!")
    choice("Draft, 1st choice").select_option("None")
    defaults.get_by_label("Download LoRA").uncheck()
    defaults.get_by_role("button", name="Save").click()
    assert other.evaluate("input => !input.checkValidity()")
    assert app.settings.get()["include_loras"] is True
    other.fill("ud-iq3_xxs")
    defaults.get_by_role("button", name="Save").click()
    eventually(lambda: app.settings.get()["include_loras"] is False)
    settings = app.settings.get()
    assert settings["default_quants"] == [["Q8_0"], ["Q6_K", "UD-IQ3_XXS"]]
    assert settings["mmproj_preference"] == ["F16", "BF16", "Q8_0"]
    assert settings["draft_preference"] == ["BF16", "F16"]
    page.reload()
    expect(choice("Row 2, 2nd choice")).to_have_value("UD-IQ3_XXS")

    normal = page.locator("[data-schedule=schedule_normal]")
    normal.get_by_label("Check every").select_option("day")
    expect(normal.locator("[data-weekday]")).to_be_hidden()
    normal.get_by_label("At", exact=True).fill("04:30")
    page.locator("form[data-form=schedules]").get_by_role("button", name="Save").click()
    eventually(lambda: app.settings.get()["schedule_normal"]["time"] == "04:30")

    page.get_by_label("New token").fill("hf_not_a_real_token")
    page.locator("form[data-form=token]").get_by_role("button", name="Save").click()
    page.get_by_role("button", name="Remove token").click()
    expect(page.get_by_role("button", name="Remove token")).to_have_count(0)
    assert app.settings.get()["token"]["set"] is False

    page.get_by_role("button", name="Rescan folder").click()
    toast(page, "Rescan finished.")

    folder = page.locator("form[data-form=folder]")
    folder.get_by_role("button", name="Choose folder").click()
    dialog = page.get_by_role("dialog", name="Choose a folder")
    dialog.get_by_role("button", name="Up one level").click()
    dialog.get_by_role("button", name="other").click()
    expect(dialog.locator("[data-folder-path]")).to_have_text(f"{app.config.share}/other")
    dialog.get_by_role("button", name="Use this folder").click()
    folder.get_by_role("button", name="Save").click()
    eventually(lambda: app.settings.get()["folder"] == "other")


def test_speed_limit(page: Page, serve: Serve, app: Container) -> None:
    page.goto(serve(app) + "/settings")
    form = page.locator("form[data-form=limits]")
    mode = form.get_by_label("When to limit")
    limit = form.get_by_label("Limit to")
    days = form.locator("[name=speed_days]")
    rule = page.locator("#speed-rule")

    def save(text: str) -> dict[str, Any]:
        form.get_by_role("button", name="Save").click()
        expect(rule).to_have_text(f"Saved: {text}")
        settings = app.settings.get()
        return {"limit": settings["speed_limit_mbps"], "window": settings["speed_window"]}

    expect(mode).to_have_value("never")
    expect(limit).to_be_hidden()
    mode.select_option("Always")
    expect(days).to_be_hidden()
    form.get_by_role("button", name="Save").click()
    expect(form.locator("[data-error]")).to_have_text("Enter a speed limit in Mbps.")
    limit.fill("80")
    assert save("80 Mbps at all times.") == {"limit": 80, "window": None}

    # Every day from 07:00 to 20:00 needs only the limit.
    mode.select_option("On a schedule")
    limit.fill("50")
    daily = {"days": [0, 1, 2, 3, 4, 5, 6], "start": "07:00", "end": "20:00", "limit_mbps": 50}
    text = "50 Mbps every day, 07:00 to 20:00. No limit at other times."
    assert save(text) == {"limit": None, "window": daily}

    days.select_option("Weekdays")
    form.get_by_label("From").fill("08:00")
    form.get_by_label("To", exact=True).fill("18:00")
    expect(form.get_by_label("Monday")).to_be_hidden()
    weekly = {"days": [0, 1, 2, 3, 4], "start": "08:00", "end": "18:00", "limit_mbps": 50}
    text = "50 Mbps on weekdays, 08:00 to 18:00. No limit at other times."
    assert save(text) == {"limit": None, "window": weekly}
    page.reload()
    expect(days).to_have_value("weekdays")

    days.select_option("Chosen days")
    form.get_by_label("Friday").uncheck()
    form.get_by_label("At other times").fill("200")
    text = "50 Mbps on Monday, Tuesday, Wednesday, Thursday, 08:00 to 18:00. 200 Mbps at other times."
    assert save(text) == {"limit": 200, "window": {**weekly, "days": [0, 1, 2, 3]}}
    page.reload()
    expect(form.get_by_label("Friday")).not_to_be_checked()
    form.get_by_label("To", exact=True).fill("08:00")
    form.get_by_role("button", name="Save").click()
    expect(form.locator("[data-error]")).to_contain_text("two different times")

    mode.select_option("No limit")
    assert save("No limit.") == {"limit": None, "window": None}


def test_serve_files(page: Page, serve: Serve, app: Container) -> None:
    page.goto(serve(app) + "/settings")
    page.get_by_role("link", name="Let other machines").click()
    state = page.locator("#sharing-state")
    expect(state).to_contain_text("Serving files is off. There is no key")
    expect(state).to_contain_text("127.0.0.1")

    form = page.locator("form[data-form=sharing]")
    form.get_by_label("Serve files to these addresses").check()
    form.get_by_role("button", name="Save").click()
    expect(form.locator("[data-error]")).to_contain_text("Allow at least one")
    form.get_by_label("Allowed IP addresses").fill("192.168.1.77/24\n\n0.0.0.0/0")
    form.get_by_role("button", name="Save").click()
    expect(form.locator("[data-error]")).to_contain_text("Create a key first")

    shown = page.locator("[data-key-text]")
    keys = page.locator("#share-keys")
    made: dict[str, str] = {}
    for name in ("desktop", "laptop"):
        page.get_by_label("New key for").fill(name)
        page.get_by_role("button", name="Create key").click()
        expect(page.locator("[data-key-name]")).to_have_text(name)
        expect(shown).to_have_text(re.compile("^hf_lllmm"))
        made[name] = shown.inner_text()
    assert all(app.sharing.unlocks(key) for key in made.values())
    page.get_by_label("New key for").fill("Laptop")
    page.get_by_role("button", name="Create key").click()
    expect(page.locator("form[data-form=key] [data-error]")).to_contain_text("already is a key")
    form.get_by_role("button", name="Save").click()
    expect(state).to_contain_text("Serving files is on.")
    expect(state).to_contain_text("every address there is")
    expect(form.get_by_label("Allowed IP addresses")).to_have_value("192.168.1.0/24\n0.0.0.0/0")

    page.reload()
    expect(shown).to_be_hidden()
    keys.get_by_role("button", name="Delete laptop").click()
    page.get_by_role("dialog").get_by_role("button", name="Delete key").click()
    expect(keys.locator("tbody tr")).to_have_count(1)
    assert app.sharing.unlocks(made["desktop"]) and not app.sharing.unlocks(made["laptop"])
    form.get_by_label("Serve files to these addresses").uncheck()
    form.get_by_role("button", name="Save").click()
    expect(state).to_contain_text("Serving files is off.")


def test_untracked_folders(page: Page, serve: Serve, app: Container) -> None:
    class Folders:
        def untracked(self) -> object:
            one = {"provider": "huggingface", "repo_id": "a/b", "path": "huggingface/a/b",
                   "size": 5_000_000_000, "files": 2}  # fmt: skip
            return {"items": [one]}

        def delete(self, path: str) -> object:
            return {"deleted_files": 2, "freed_bytes": 5_000_000_000}

    url = serve(dataclasses.replace(app, folders=Folders()))  # type: ignore[arg-type]
    page.goto(url + "/settings")
    page.get_by_role("button", name="Delete").click()
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("Frees 5.0 GB")
    with page.expect_request("**/untracked/delete"):
        dialog.get_by_role("button", name="Delete").click()
    expect(dialog).to_be_hidden()


def test_login(page: Page, serve: Serve, app: Container) -> None:
    config = dataclasses.replace(app.config, password="open sesame")
    url = serve(dataclasses.replace(app, config=config))
    page.goto(url + "/settings")
    expect(page).to_have_url(url + "/login?next=%2Fsettings")
    page.get_by_label("Password").fill("wrong")
    page.get_by_role("button", name="Log in").click()
    expect(page.locator("form .error")).to_have_text("Wrong password.")
    page.get_by_label("Password").fill("open sesame")
    page.get_by_role("button", name="Log in").click()
    expect(page).to_have_url(url + "/settings")
    page.get_by_role("button", name="Log out").click()
    expect(page).to_have_url(url + "/login")
    page.goto(url + "/models")
    expect(page).to_have_url(re.compile("/login"))


def test_help(page: Page, serve: Serve, make_app: Callable[[], Container]) -> None:
    url = serve(make_app())
    page.goto(url)
    expect(page).to_have_url(url + "/setup")
    page.get_by_role("link", name="Help", exact=True).click()
    expect(page.get_by_role("heading", level=1)).to_have_text("User guide")
    page.get_by_role("link", name="Hugging Face token").click()
    expect(page).to_have_url(url + "/help/installation#password-and-token")
    expect(page.get_by_role("heading", name="Password and token")).to_be_in_viewport()
    picture = page.get_by_role("img", name=re.compile("The setup page"))
    assert picture.evaluate("image => image.decode().then(() => image.naturalWidth)") > 0


def test_phone_width_does_not_scroll_sideways(page: Page, serve: Serve, seeded: Container) -> None:
    url = serve(seeded)
    page.set_viewport_size({"width": 390, "height": 780})
    for path in ("/models", f"/models/{model_id(seeded)}", "/downloads", "/activity", "/settings", "/settings/sharing",
                 "/help", "/help/installation"):
        page.goto(url + path)
        assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 0, path


def test_choosing_a_quant_in_the_preview_adds_the_model(page: Page, serve: Serve, app: Container) -> None:
    app.settings.update({"default_quants": [["Q1_NONE"]]})
    page.goto(serve(app) + "/models")
    page.get_by_label("Add models").fill("unsloth/gemma-3-4b-it-GGUF")
    page.get_by_role("button", name="Preview").click()
    preview = page.locator("#preview")
    expect(preview).to_contain_text("Check this")
    preview.get_by_label("Add this model").uncheck()
    preview.get_by_label("Q4_K_M 2.5 GB").check()
    expect(preview.get_by_label("Add this model")).to_be_checked()
    preview.get_by_role("button", name="Download").click()
    toast(page, "Added 1 model.")
    assert app.models.detail(app.db.scalar("SELECT id FROM models"))["model"]["quants"] == ["Q4_K_M"]


def test_days_are_calendar_days(page: Page, serve: Serve, seeded: Container) -> None:
    model_id = seeded.db.scalar("SELECT id FROM models WHERE priority = 'normal' ORDER BY id")
    check = seeded.models.detail(model_id)["model"]["next_check_at"]
    assert check is not None
    when = datetime.fromisoformat(check).astimezone()
    early = when.replace(hour=0, minute=0) - timedelta(hours=5)
    for moment, text in ((early - timedelta(days=1), "in 2 days"), (early - timedelta(days=0, hours=18), "tomorrow")):
        page.clock.set_fixed_time(moment)
        page.goto(serve(seeded) + f"/models/{model_id}")
        expect(page.locator("#model-state")).to_contain_text(text)


def test_view_a_model_card(page: Page, serve: Serve, seeded: Container) -> None:
    number = model_id(seeded)
    repo = seeded.db.scalar("SELECT repo_id FROM models WHERE id = ?", (number,))
    seeded.storage.prepare(seeded.config.share / "llm")
    card = seeded.storage.file_path("huggingface", repo, "README.md")
    card.parent.mkdir(parents=True)
    card.write_text("---\nlicense: mit\n---\n# Card\n\n![chart](https://pics.example/a.png)\n")
    asked: list[str] = []

    def picture(route: Route) -> None:
        asked.append(route.request.url)
        route.fulfill(content_type="image/svg+xml", body='<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9"/>')

    page.context.route("https://pics.example/**", picture)
    page.goto(f"{serve(seeded)}/models/{number}")
    with page.expect_popup() as opened:
        page.get_by_role("link", name="View README.md").click()
    view = opened.value
    expect(view.get_by_role("heading", name="Card")).to_be_visible()
    assert asked == []
    view.get_by_role("link", name="Load external images").click()
    expect(view.get_by_role("link", name="Load external images")).to_have_count(0)
    image = view.get_by_role("img", name="chart")
    expect(image).to_have_js_property("naturalWidth", 9)
    assert asked == ["https://pics.example/a.png"]
