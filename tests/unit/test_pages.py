"""The server-rendered pages. What happens in the browser is in tests/e2e."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable
from typing import Any

import pytest
from flask.testing import FlaskClient

from lllmm.api.format import size
from lllmm.container import Container
from lllmm.db import now
from lllmm.web.app import create_app
from lllmm.web.pages import local_path
from tests.support.seed import seed
from tests.support.waiting import eventually


@pytest.fixture
def seeded(app: Container) -> Container:
    seed(app, 300)
    return app


@pytest.fixture
def client(seeded: Container) -> FlaskClient:
    return create_app(seeded).test_client()


def page(client: FlaskClient, path: str, status: int = 200) -> str:
    response = client.get(path, headers={"Accept": "text/html"})
    assert response.status_code == status, (path, response.status_code)
    return response.get_data(as_text=True)


def rows(html: str) -> int:
    return len(re.findall(r'<tr data-key="', html))


@pytest.mark.parametrize(
    ("count", "text"),
    [
        (None, "–"), (0, "0 B"), (999, "999 B"), (1000, "1.0 kB"), (24_300_000, "24.3 MB"),
        (99_960_000_000, "100 GB"), (41_100_000_000, "41.1 GB"), (14_297_000_000_000, "14,297 GB"),
    ],
)  # fmt: skip
def test_sizes(count: int | None, text: str) -> None:
    assert size(count) == text


def test_front_page_goes_to_the_models(client: FlaskClient) -> None:
    assert client.get("/").headers["Location"] == "/models"


def test_models_are_paged(client: FlaskClient) -> None:
    html = page(client, "/models")
    assert rows(html) == 50 and "1–50 of 300 models" in html
    html = page(client, "/models?page_size=100&page=3")
    assert rows(html) == 100 and "201–300 of 300 models" in html
    assert rows(page(client, "/models?page_size=25")) == 25
    assert rows(page(client, "/models?page_size=77")) == 50


def test_filters_stay_in_the_links_and_controls(client: FlaskClient) -> None:
    html = page(client, "/models?q=qwen&priority=normal&sort=local_bytes&order=desc&page_size=25")
    assert 'value="qwen"' in html
    assert '<option value="normal" selected>' in html
    assert "page=2" in html and "q=qwen" in html
    assert 'aria-sort="descending"' in html
    assert "Clear filters" in html


def test_a_bad_bookmark_still_works(client: FlaskClient) -> None:
    html = page(client, "/models?sort=nonsense&page=-1&status=&colour=red")
    assert rows(html) == 50


def test_past_the_last_page(client: FlaskClient) -> None:
    assert client.get("/models?page=99").headers["Location"] == "/models?page=6"
    assert re.fullmatch(r"/activity\?page=\d+", client.get("/activity?page=999999").headers["Location"])
    assert "page=" in client.get("/downloads?page=999").headers["Location"]
    assert client.get("/models/1?page=5").headers["Location"] == "/models/1?page=1"


def test_empty_states(app: Container) -> None:
    client = create_app(app).test_client()
    assert "Paste a Hugging Face name" in page(client, "/models")
    assert "Nothing is waiting" in page(client, "/downloads")
    assert "Add a model" in page(client, "/activity") or "Settings" in page(client, "/activity")
    assert "No model matches" in page(client, "/models?q=nothing")
    assert "Nothing matches" in page(client, "/activity?level=error")


def test_setup_comes_first(make_app: Callable[[], Container]) -> None:
    app = make_app()
    client = create_app(app).test_client()
    for path in ("/models", "/models/1", "/downloads", "/activity"):
        assert client.get(path).headers["Location"] == "/setup"
    html = page(client, "/setup")
    assert f"<output data-folder-name>{app.config.share}</output>" in html and '<option value="UD-Q4_K_XL" selected>' in html
    assert page(client, "/settings")


def test_setup_is_only_shown_once(client: FlaskClient) -> None:
    assert client.get("/setup").headers["Location"] == "/models"


def test_model_page(client: FlaskClient, seeded: Container) -> None:
    html = page(client, "/models/1")
    assert "Quants" in html and "Block list" in html and "Remove model" in html
    html = page(client, "/models/1?category=small&q=read&selected=true&status=up_to_date")
    assert "README.md" in html and "LICENSE" not in html
    assert "No file matches" in page(client, "/models/1?q=zzz")


def test_model_page_shows_what_needs_the_user(client: FlaskClient, seeded: Container) -> None:
    def first(status: str) -> int:
        return seeded.db.scalar("SELECT id FROM models WHERE status = ?", (status,))

    html = page(client, f"/models/{first('missing_local')}")
    assert "Missing files" in html and "Download again" in html
    assert "Keep mine" in page(client, f"/models/{first('conflict')}")
    assert "Accept the new repo" in page(client, f"/models/{first('replaced_upstream')}")
    assert "See the downloads" in page(client, f"/models/{first('failed')}")


def test_model_page_with_many_problem_files_and_lora(seeded: Container) -> None:
    client = create_app(seeded).test_client()
    model_id = seeded.db.scalar("SELECT id FROM models WHERE kind = 'lora' LIMIT 1")
    seeded.db.execute("UPDATE models SET base_models = '[\"org/base\"]' WHERE id = ?", (model_id,))
    seeded.db.execute("UPDATE files SET status = 'missing_local' WHERE model_id = ?", (model_id,))
    html = page(client, f"/models/{model_id}")
    assert "needs the base model org/base" in html
    assert "more</li>" in html


def test_model_page_blocks_overrides_and_files_gone_upstream(seeded: Container) -> None:
    client = create_app(seeded).test_client()
    seeded.db.execute(
        "INSERT INTO block_rules (model_id, pattern, created_at) VALUES (1, 'Old/*', ?)", (now(),)
    )
    seeded.db.execute(
        "UPDATE files SET status = 'removed_upstream', upstream = 0 WHERE model_id = 1 AND quant = 'Q8_0'"
    )
    seeded.db.execute("UPDATE files SET category_override = 'other' WHERE model_id = 1")
    html = page(client, "/models/1")
    assert "Old/*" in html
    assert "Not available upstream" in html
    assert "Automatic" in html


def test_unknown_model_is_a_page_for_people_and_json_for_scripts(client: FlaskClient) -> None:
    html = page(client, "/models/9999", 404)
    assert "<!doctype html>" in html and "No such model." in html
    response = client.get("/models/9999")
    assert response.get_json()["error"]["code"] == "not_found"


def test_downloads_are_grouped(client: FlaskClient) -> None:
    html = page(client, "/downloads")
    assert "Move to top" in html and "<progress" in html
    assert "Retry" in html or "Resume" in html
    assert "data-active" in html or "held" in html


def test_activity_filters(client: FlaskClient) -> None:
    html = page(client, "/activity?level=error&kind=synced&model_id=2")
    assert "One model only." in html
    html = page(client, "/activity?level=warning&page_size=25")
    assert 0 < rows(html) <= 25


def test_settings_page(app: Container) -> None:
    app.settings.update({"quota_bytes": 5 * 10**11})
    client = create_app(app).test_client()
    html = page(client, "/settings")
    assert 'value="500"' in html and "No token" in html
    app.settings.update({"hf_token": "hf_x", "quota_bytes": None})
    html = page(client, "/settings")
    assert "Remove token" in html


def test_settings_page_with_a_token_from_the_environment(app: Container) -> None:
    config = dataclasses.replace(app.config, hf_token="hf_x")
    app.settings._config = config  # type: ignore[attr-defined]
    assert "Set by the HF_TOKEN" in page(create_app(app).test_client(), "/settings")


def test_untracked_folders_are_listed(app: Container) -> None:
    class Folders:
        def untracked(self) -> Any:
            folder = {"provider": "huggingface", "repo_id": "a/b", "path": "huggingface/a/b",
                      "size": 5_000_000_000, "files": 2}  # fmt: skip
            return {"items": [folder]}

    client = create_app(dataclasses.replace(app, folders=Folders())).test_client()  # type: ignore[arg-type]
    html = page(client, "/settings")
    assert "huggingface/a/b" in html and "Adopt" in html and "5.0 GB" in html


def test_preview_in_the_page_and_on_its_own(app: Container) -> None:
    app.runner.start()
    client = create_app(app).test_client()
    refs = ["openai/gpt-oss-20b", "nobody/nothing", "unsloth/gemma-3-4b-it-GGUF"]
    preview = client.post("/api/v1/previews", json={"refs": refs}).get_json()
    eventually(lambda: app.jobs.get(preview["job"]["id"])["status"] == "done")
    html = page(client, f"/previews/{preview['id']}/fragment")
    assert "Not found" in html and "data-download" in html and "Single files" in html
    assert f'data-preview="{preview["id"]}"' in page(client, f"/models?preview={preview['id']}")
    page(client, "/previews/999/fragment", 404)
    for value in ("999", "abc", "1" * 30):
        assert "data-preview=" not in page(client, f"/models?preview={value}")


def test_preview_that_is_still_running_or_failed(app: Container) -> None:
    client = create_app(app).test_client()
    # The job runner is not started, so the job stays queued.
    preview = client.post("/api/v1/previews", json={"refs": ["a/b"]}).get_json()
    html = page(client, f"/models?preview={preview['id']}")
    assert "data-pending" in html and "Looking up" in html
    assert "data-active" in html
    app.db.execute("UPDATE jobs SET status = 'failed', message = 'Broke.'")
    assert "Broke." in page(client, f"/previews/{preview['id']}/fragment")


def test_logout_button_only_with_a_password(app: Container) -> None:
    assert 'data-action="logout"' not in page(create_app(app).test_client(), "/models")
    config = dataclasses.replace(app.config, password="pw")
    client = create_app(dataclasses.replace(app, config=config)).test_client()
    client.post("/api/v1/session", json={"password": "pw"})
    assert 'data-action="logout"' in page(client, "/models")


@pytest.mark.parametrize(
    ("target", "result"),
    [
        (None, "/"), ("", "/"), ("/models?q=a", "/models?q=a"), ("//evil.com", "/"),
        ("https://evil.com", "/"), ("/\\evil.com", "/"), ("/\t/evil.com", "/"), ("javascript:x", "/"),
    ],
)  # fmt: skip
def test_login_only_returns_to_this_app(target: str | None, result: str) -> None:
    assert local_path(target) == result
