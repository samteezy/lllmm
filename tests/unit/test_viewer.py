"""Reading downloaded text files. The files come from the internet, so they may be hostile."""

from __future__ import annotations

from pathlib import Path

import pytest
from flask.testing import FlaskClient
from markupsafe import Markup

from lllmm.web import viewer
from lllmm.web.app import create_app
from tests.unit.test_sync import REPO, World, blob, world

__all__ = ["world"]

CARD = b"""---
license: mit
---
# Title

| a | b |
|---|---|
| 1 | 2 |

<div align="center"><img src="https://pics.example/a.png" alt="chart"></div>
<script>alert(1)</script>
"""


def markdown(text: str, *, external: bool = False) -> viewer.View:
    return viewer.render("README.md", text.encode(), external=external)


def test_markdown() -> None:
    view = viewer.render("README.MD", CARD, external=False)
    assert view.html is not None and view.front_matter == "license: mit"
    assert "<h1>Title</h1>" in view.html and "<td>1</td>" in view.html
    assert '<div align="center">' in view.html and 'alt="chart"' in view.html
    assert "script" not in view.html and "alert" not in view.html


@pytest.mark.parametrize(
    "text",
    [
        "![x](https://pics.example/a.png)",
        "![x](//pics.example/a.png)",
        "![x](HTTP://pics.example/a.png)",
        '<img src="https://pics.example/a.png">',
        '<picture><source srcset="https://pics.example/b.png"><img src="https://pics.example/a.png"></picture>',
    ],
)
def test_external_images_wait_for_the_user(text: str) -> None:
    view = markdown(text)
    assert view.external and "pics.example" not in str(view.html)
    view = markdown(text, external=True)
    assert view.external and "pics.example/a.png" in str(view.html)


@pytest.mark.parametrize(
    "text",
    [
        '<p style="background: url(https://evil.example/x)" onclick="x()">t</p>',
        '<iframe src="https://evil.example"></iframe><video src="https://evil.example/v"></video>',
        '<form action="https://evil.example"><input name="password"></form>',
        '<style>@import "https://evil.example"</style><link rel="stylesheet" href="https://evil.example">',
        '<img srcset="https://evil.example/a 2x"><svg><image href="https://evil.example/a"/></svg>',
        '<a href="javascript:evil.example">t</a><img src="data:image/png;base64,evil.example">',
        "[t](/evil.example) ![t](/evil.example)",
    ],
)
def test_nothing_else_gets_through(text: str) -> None:
    for external in (False, True):
        view = markdown(text, external=external)
        assert "evil.example" not in str(view.html) and "onclick" not in str(view.html)
        assert not view.external


def test_links_open_elsewhere_without_a_referrer() -> None:
    html = str(markdown("[site](https://site.example)").html)
    assert 'href="https://site.example"' in html and 'target="_blank"' in html
    assert 'rel="noopener noreferrer"' in html


def test_very_long_markdown_is_shown_as_text() -> None:
    text = "<div>" * viewer.MAX_MARKDOWN
    view = markdown(f"---\na: 1\n---\n{text}")
    assert view.html is None and view.text == text and view.front_matter == "a: 1"
    assert markdown(f"---\n{text}\n---\n# Short").html == Markup("<h1>Short</h1>\n")


def test_text_and_json() -> None:
    assert viewer.render("a.txt", b"\xef\xbb\xbf<b>\r\n\xff", external=False).text == "<b>\n\ufffd"
    assert viewer.render("a.json", '{"a":["é"]}'.encode(), external=False).text == '{\n  "a": [\n    "é"\n  ]\n}'
    for kept in ('{\n"a": 1.0E5}', '{"a":', "[" * 200_000):
        assert viewer.render("a.json", kept.encode(), external=False).text == kept


@pytest.fixture
def client(world: World) -> FlaskClient:
    return create_app(world.app).test_client()


def address(world: World, files: dict[str, bytes], path: str) -> str:
    model_id = world.add(REPO, files)
    world.download()
    return f"/models/{model_id}/files/{world.file_id(model_id, path)}"


def test_page(world: World, client: FlaskClient) -> None:
    url = address(world, {"README.md": CARD, "m-Q4_K_M.gguf": blob("q4")}, "README.md")
    html = client.get(url.split("/files")[0]).get_data(as_text=True)
    assert html.count(">View</a>") == 1 and f'href="{url}" target="_blank"' in html

    response = client.get(url)
    html = response.get_data(as_text=True)
    assert "<h1>Title</h1>" in html and "Load external images" in html and "pics.example" not in html
    assert "img-src 'self';" in response.headers["Content-Security-Policy"]

    response = client.get(f"{url}?external=1")
    html = response.get_data(as_text=True)
    assert "pics.example/a.png" in html and "Load external images" not in html
    assert "img-src 'self' https: http:;" in response.headers["Content-Security-Policy"]
    assert "img-src 'self';" in client.get(url).headers["Content-Security-Policy"]


def test_plain_text_is_escaped_and_cut(world: World, client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    url = address(world, {"README.md": b"x", "a.json": b'"<script>"' + b" " * 50}, "a.json")
    model_id = int(url.split("/")[2])
    if not world.file(model_id, "a.json")["selected"]:
        world.app.files.update_selection(model_id, {"select_files": [world.file_id(model_id, "a.json")]})
        world.download()
    html = client.get(url).get_data(as_text=True)
    assert "&lt;script&gt;" in html and "<script>" not in html and "Only the first" not in html
    monkeypatch.setattr(viewer, "MAX_BYTES", 5)
    html = client.get(url).get_data(as_text=True)
    assert "Only the first 5 B" in html and "script" not in html


def test_what_cannot_be_viewed(world: World, client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    url = address(world, {"README.md": b"x", "m-Q4_K_M.gguf": blob("q4")}, "README.md")
    model_id = int(url.split("/")[2])
    weights = world.file_id(model_id, "m-Q4_K_M.gguf")
    assert client.get(f"/models/{model_id}/files/{weights}").status_code == 404
    assert client.get(f"/models/{model_id}/files/999").status_code == 404
    assert client.get(f"/models/999/files/{weights}").status_code == 404
    place = world.app.storage.file_path("huggingface", REPO, "README.md")

    def refuse(*_: object) -> bytes:
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr(type(world.app.storage), "read", refuse)
        assert client.get(url).status_code == 409
    place.unlink()
    assert client.get(url).status_code == 404
    secret = Path(world.app.config.share) / "secret.md"
    secret.write_text("secret")
    place.symlink_to(secret)
    response = client.get(url)
    assert response.status_code >= 400 and "secret" not in response.get_data(as_text=True)
