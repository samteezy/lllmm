"""Turns a downloaded text file into something to read in the browser.

The text comes from the internet, so the HTML made from it is cleaned. The Content-Security-Policy
in api/security.py is the second barrier: it refuses scripts, and images from other hosts.
"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import dataclass

import nh3
from markdown_it import MarkdownIt
from markupsafe import Markup

MARKDOWN = (".md", ".markdown")
SUFFIXES = (*MARKDOWN, ".txt", ".json")
MAX_BYTES = 2_000_000
"""More than this is cut off. A tokenizer.json can be tens of megabytes."""
MAX_MARKDOWN = 200_000
"""Longer Markdown is shown as plain text: deeply nested text could take minutes to render."""

_FRONT_MATTER = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", re.DOTALL)
_WEB = re.compile(r"(?:https?:)?//", re.IGNORECASE)
_MAIL = re.compile(r"mailto:", re.IGNORECASE)
_PARSER = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])

_ATTRIBUTES = deepcopy(nh3.ALLOWED_ATTRIBUTES)
for _tag in ("p", "div", "img", "h1", "h2", "h3", "h4", "h5", "h6"):
    # Model cards are often centred this way.
    _ATTRIBUTES.setdefault(_tag, set()).add("align")


@dataclass(frozen=True, slots=True)
class View:
    text: str | None = None
    """Shown as it is."""
    html: Markup | None = None
    """Shown instead of text. Already cleaned."""
    front_matter: str | None = None
    external: bool = False
    """Whether it uses images from other hosts, loaded or not."""


def viewable(path: str) -> bool:
    return path.lower().endswith(SUFFIXES)


def render(path: str, data: bytes, *, external: bool) -> View:
    """Images from other hosts are left out unless external is true."""
    text = data.decode("utf-8-sig", "replace").replace("\r\n", "\n")
    name = path.lower()
    if name.endswith(MARKDOWN):
        return _markdown(text, external)
    return View(text=_json(text) if name.endswith(".json") else text)


def _json(text: str) -> str:
    """Spread out JSON that is all on one line. Anything else is shown the way it was written."""
    if "\n" in text.strip():
        return text
    try:
        return json.dumps(json.loads(text), indent=2, ensure_ascii=False)
    except (ValueError, RecursionError):
        return text


def _markdown(text: str, external: bool) -> View:
    front_matter = None
    if (match := _FRONT_MATTER.match(text)) is not None:
        front_matter, text = match[1], text[match.end() :]
    if len(text) > MAX_MARKDOWN:
        return View(text=text, front_matter=front_matter)
    found = False

    def check(tag: str, attribute: str, value: str) -> str | None:
        nonlocal found
        if (tag, attribute) == ("img", "src"):
            # Relative addresses would lead to this app, which does not serve the files.
            if not _WEB.match(value):
                return None
            found = True
            return value if external else None
        if (tag, attribute) == ("a", "href"):
            return value if _WEB.match(value) or _MAIL.match(value) else None
        # Any other address is of no use here, such as the source of a quote.
        return None if attribute in ("cite", "src", "href") else value

    html = nh3.clean(
        _PARSER.render(text),
        attributes=_ATTRIBUTES,
        attribute_filter=check,
        url_schemes={"http", "https", "mailto"},
        set_tag_attribute_values={"a": {"target": "_blank"}},
        link_rel="noopener noreferrer",
    )
    return View(html=Markup(html), front_matter=front_matter, external=found)
