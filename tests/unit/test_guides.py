"""The Help page, and that the links in the guides work there."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable
from pathlib import Path

import pytest
from flask.testing import FlaskClient

from lllmm.container import Container
from lllmm.web import guides
from lllmm.web.app import create_app

ROOT = Path(__file__).parents[2]
PAGES = ("/help", "/help/installation")


@pytest.fixture
def client(make_app: Callable[[], Container]) -> FlaskClient:
    """Setup is not finished."""
    return create_app(make_app()).test_client()


def page(client: FlaskClient, path: str) -> str:
    response = client.get(path)
    assert response.status_code == 200, path
    return response.get_data(as_text=True)


def test_both_guides_are_shown_before_setup(client: FlaskClient) -> None:
    html = page(client, "/help")
    assert '<h1 id="user-guide">User guide</h1>' in html
    assert html.count('href="/help" aria-current="page"') == 2
    assert '<a href="/help/installation">Installation and setup</a>' in html
    assert '<h1 id="installation-and-setup">' in page(client, "/help/installation")


def test_every_link_and_image_leads_somewhere(client: FlaskClient) -> None:
    html = {path: page(client, path) for path in PAGES}
    ids = {path: re.findall(r' id="([^"]+)"', text) for path, text in html.items()}
    images = 0
    for path, text in html.items():
        article = text[text.index("<article") : text.index("</article>")]
        assert len(ids[path]) == len(set(ids[path]))
        for link in re.findall(r'href="([^"]+)"', article):
            target, _, anchor = link.partition("#")
            if target.startswith(guides.SOURCE):
                assert (ROOT / target.removeprefix(guides.SOURCE)).is_file(), link
            elif not target.startswith("https://"):
                target = target or path
                assert target in PAGES and (not anchor or anchor in ids[target]), (path, link)
        for image in re.findall(r'src="([^"]+)"', article):
            response = client.get(image)
            assert (response.status_code, response.mimetype) == (200, "image/png"), image
            images += 1
    assert images


def test_links_are_rewritten() -> None:
    html = guides.render(
        "# Two `words`, (A)\n\n# Two words, A\n\n[a](#x) [b](installation.md#y) [c](../Dockerfile) "
        "[d](https://site.example) ![e](images/e.png) <b>f</b>"
    ).html
    assert 'id="two-words-a"' in html and 'id="two-words-a-1"' in html
    assert '<a href="#x">' in html and '<a href="/help/installation#y">' in html
    new_tab = 'target="_blank" rel="noopener noreferrer"'
    assert f'<a href="{guides.SOURCE}Dockerfile" {new_tab}>' in html
    assert f'<a href="https://site.example" {new_tab}>' in html
    assert 'src="/help/images/e.png"' in html and "&lt;b&gt;" in html


@pytest.mark.parametrize(
    "path", ["/help/nope", "/help/maintaining-docs", "/help/images/nope.png", "/help/images/..%2fuser-guide.md"]
)
def test_nothing_else_is_served(client: FlaskClient, path: str) -> None:
    assert client.get(path).status_code == 404


def test_help_needs_the_password(app: Container) -> None:
    config = dataclasses.replace(app.config, password="open sesame")
    client = create_app(dataclasses.replace(app, config=config)).test_client()
    for path in (*PAGES, "/help/images/setup.png"):
        response = client.get(path, headers={"Accept": "text/html"})
        assert response.status_code == 302 and "/login?" in response.headers["Location"]
