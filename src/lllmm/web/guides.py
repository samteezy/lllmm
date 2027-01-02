"""The guides from docs/, as shown on the Help page.

They are our own text, so unlike in viewer.py links within the app and images are kept. Raw HTML is
shown as text.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from markdown_it import MarkdownIt
from markdown_it.token import Token
from markupsafe import Markup

HELP = "/help"
SOURCE = "https://github.com/samteezy/lllmm/blob/main/"
"""Where links to other files of the project lead."""

_FILES = {"": "user-guide.md", "installation": "installation.md"}
"""The end of the address of each guide, and its file in docs/."""
_ADDRESSES = {
    f"docs/{file}": f"{HELP}/{name}" if name else HELP for name, file in _FILES.items()
}
_PARSER = MarkdownIt("commonmark", {"html": False}).enable("table")


@dataclass(frozen=True, slots=True)
class Guide:
    title: str
    html: Markup


def folder() -> Path:
    """Inside the installed package, or at the top of a source checkout."""
    packaged = Path(__file__).parent.parent / "docs"
    return packaged if packaged.exists() else Path(__file__).parents[3] / "docs"


def load() -> dict[str, Guide]:
    """By the end of their address. The first one is the start page."""
    return {
        name: render((folder() / file).read_text(encoding="utf-8")) for name, file in _FILES.items()
    }


def render(text: str) -> Guide:
    tokens = _PARSER.parse(text)
    title = ""
    seen: dict[str, int] = {}
    for token, inline in zip(tokens, tokens[1:], strict=False):
        if token.type == "heading_open":
            words = "".join(t.content for t in inline.children or ())
            title = title or words
            token.attrSet("id", _anchor(words, seen))
    _rewrite(tokens)
    return Guide(title, Markup(_PARSER.renderer.render(tokens, _PARSER.options, {})))


def _anchor(words: str, seen: dict[str, int]) -> str:
    """The same as on GitHub, so that links work in both places."""
    anchor = re.sub(r"[^\w\- ]", "", words.lower()).replace(" ", "-")
    count = seen.get(anchor, 0)
    seen[anchor] = count + 1
    return f"{anchor}-{count}" if count else anchor


def _rewrite(tokens: Sequence[Token]) -> None:
    for token in tokens:
        _rewrite(token.children or ())
        name = {"link_open": "href", "image": "src"}.get(token.type)
        if name is None:
            continue
        address = _address(str(token.attrs[name]))
        token.attrSet(name, address)
        if name == "href" and not address.startswith(("#", HELP)):
            token.attrSet("target", "_blank")
            token.attrSet("rel", "noopener noreferrer")


def _address(target: str) -> str:
    if target.startswith(("#", "https://", "http://", "mailto:")):
        return target
    path, hash_, anchor = target.partition("#")
    path = posixpath.normpath(posixpath.join("docs", path))
    if path.startswith("docs/images/"):
        return HELP + path.removeprefix("docs")
    return _ADDRESSES.get(path, SOURCE + path) + hash_ + anchor
