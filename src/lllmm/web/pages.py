"""The pages. They read from the same services as the API; every change goes through /api/v1."""

from __future__ import annotations

import re
from typing import Any, cast
from urllib.parse import urlencode

from flask import Blueprint, Flask, g, redirect, render_template, request, send_from_directory, url_for
from werkzeug.wrappers import Response

from lllmm import dto
from lllmm.api import format as words
from lllmm.api.security import Auth, allow_external_images
from lllmm.api.status import build_status
from lllmm.api.validator import Contract
from lllmm.container import Container
from lllmm.domain import NotFound
from lllmm.web import guides, viewer

PAGE_SIZES = (25, 50, 100)
COMMON_QUANTS = (
    "F32", "BF16", "F16", "Q8_0", "UD-Q6_K_XL", "Q6_K", "UD-Q5_K_XL", "Q5_K_M", "Q5_K_S",
    "UD-Q4_K_XL", "UD-Q4_K_M", "Q4_K_M", "Q4_K_S", "Q4_0", "IQ4_NL", "IQ4_XS",
    "UD-Q3_K_XL", "Q3_K_M", "Q3_K_S", "UD-Q2_K_XL", "Q2_K",
)  # fmt: skip
"""Offered in the lists, largest first. Any other label can be typed."""
DEFAULT_QUANTS = (("UD-Q4_K_XL", "Q4_K_M", "Q4_K_S"),)
"""Filled in at setup. Unsloth has the first one for most models, and others have the second."""
ORDINALS = ("1st", "2nd", "3rd", *(f"{n}th" for n in range(4, 21)))


def local_path(target: str | None) -> str:
    """Where to go after logging in. Never another website."""
    if not target or not target.startswith("/") or target.startswith("//"):
        return "/"
    # Browsers read a backslash as a slash and drop tabs and newlines.
    if "\\" in target or not target.isprintable():
        return "/"
    return "/" + target[1:]


class Pages:
    def __init__(self, app: Container, contract: Contract, auth: Auth) -> None:
        self.app = app
        self.contract = contract
        self.auth = auth
        self.guides = guides.load()

    # Helpers

    def params(self, operation_id: str) -> dict[str, Any]:
        """The query string, checked like the API does. What is wrong in a bookmark is ignored."""
        operation = self.contract.operations[operation_id]
        names = {p.name for p in operation.parameters if p.location == "query"}
        raw = {
            k: v[-1:] for k, v in request.args.to_dict(flat=False).items() if k in names and v[-1]
        }
        values, _ = self.contract.parse_parameters(operation, "query", raw)
        for p in operation.parameters:
            if p.location == "query" and "default" in p.schema:
                values.setdefault(p.name, p.schema["default"])
        if values.get("page_size") not in (None, *PAGE_SIZES):
            values["page_size"] = 50
        return values

    def context(self) -> dict[str, Any]:
        status = build_status(self.app, login_required=self.auth.required, logged_in=g.logged_in)
        busy = self.app.db.scalar("SELECT count(*) FROM jobs WHERE status IN ('queued', 'running')")
        downloads = status["downloads"]
        return {
            "status": status,
            "active": bool(downloads["active"] or downloads["queued"] or busy),
        }

    def render(self, template: str, **values: Any) -> str:
        return render_template(template, **self.context(), **values)

    def needs_setup(self) -> Response | None:
        if self.app.db.get_setting("setup_complete"):
            return None
        return redirect(url_for("pages.setup"))

    @staticmethod
    def past_the_end(total: int, page: int, page_size: int) -> Response | None:
        """After deleting, or from an old bookmark: go to the last page there is."""
        last = max(1, -(-total // page_size))
        if page <= last:
            return None
        args = {**request.args.to_dict(), "page": str(last)}
        assert request.endpoint is not None
        path = url_for(request.endpoint, **(request.view_args or {}))
        return redirect(f"{path}?{urlencode(args)}")

    # Views

    def index(self) -> Response:
        return redirect(url_for("pages.models"))

    def login(self) -> str | Response:
        target = local_path(request.args.get("next"))
        if g.logged_in:
            return redirect(target)
        return render_template("login.html", target=target)

    def setup(self) -> str | Response:
        if self.app.db.get_setting("setup_complete"):
            return redirect(url_for("pages.models"))
        return self.render("setup.html", settings=self.app.settings.get(), share=self.app.config.share)

    def models(self) -> str | Response:
        if (other := self.needs_setup()) is not None:
            return other
        query = self.params("listModels")
        listing = self.app.models.listing(
            q=query.get("q"),
            status=query.get("status"),
            kind=query.get("kind"),
            priority=query.get("priority"),
            sort=query["sort"],
            order=query["order"],
            page=query["page"],
            page_size=query["page_size"],
        )
        if (other := self.past_the_end(listing["total"], query["page"], query["page_size"])) is not None:
            return other
        preview_id = request.args.get("preview", "")
        preview: dto.Preview | None = None
        if preview_id.isascii() and preview_id.isdigit() and len(preview_id) < 18:
            try:
                preview = self.app.models.get_preview(int(preview_id))
            except NotFound:
                preview = None
        filtered = any(query.get(k) for k in ("q", "status", "kind", "priority"))
        return self.render(
            "models.html", listing=listing, query=query, preview=preview, filtered=filtered
        )

    def preview(self, preview_id: int) -> str:
        """The part of the Models page that shows what adding would download."""
        return render_template("_preview.html", preview=self.app.models.get_preview(preview_id))

    def model(self, model_id: int) -> str | Response:
        if (other := self.needs_setup()) is not None:
            return other
        detail = self.app.models.detail(model_id)
        query = self.params("listFiles")

        def files(status: str | None = None, page: int = 1, page_size: int = 200) -> dto.FileList:
            return self.app.files.listing(
                model_id,
                q=None,
                category=None,
                status=status,
                selected=None,
                page=page,
                page_size=page_size,
            )

        listing = self.app.files.listing(
            model_id,
            q=query.get("q"),
            category=query.get("category"),
            status=query.get("status"),
            selected=query.get("selected"),
            page=query["page"],
            page_size=query["page_size"],
        )
        if (other := self.past_the_end(listing["total"], query["page"], query["page_size"])) is not None:
            return other
        # These two need the user, so they are shown above the table, not only inside it.
        missing = files("missing_local")
        conflicts = files("conflict")
        gone = files("removed_upstream")
        return self.render(
            "model.html",
            detail=detail,
            model=detail["model"],
            listing=listing,
            query=query,
            missing=missing,
            conflicts=conflicts,
            gone_quants={f["quant"] for f in gone["items"] if f["quant"]},
            file_count=files(page_size=1)["total"],
            filtered=any(query.get(k) is not None for k in ("q", "category", "status", "selected")),
        )

    def view(self, model_id: int, file_id: int) -> str:
        """One downloaded text file, to read."""
        file = self.app.files.read(model_id, file_id, viewer.MAX_BYTES)
        if not viewer.viewable(file.path):
            raise NotFound("This kind of file cannot be viewed here.")
        external = request.args.get("external") == "1"
        if external:
            allow_external_images()
        return render_template(
            "view.html",
            view=viewer.render(file.path, file.data, external=external),
            file=file,
            model_id=model_id,
            file_id=file_id,
            external=external,
            limit=viewer.MAX_BYTES,
        )

    def downloads(self) -> str | Response:
        if (other := self.needs_setup()) is not None:
            return other
        query = self.params("listDownloads")
        listing = self.app.downloads.listing(query["page"], query["page_size"])
        if (other := self.past_the_end(listing["total"], query["page"], query["page_size"])) is not None:
            return other
        return self.render("downloads.html", listing=listing, query=query)

    def activity(self) -> str | Response:
        if (other := self.needs_setup()) is not None:
            return other
        query = self.params("listActivity")
        listing = self.app.activity.listing(
            query["page"],
            query["page_size"],
            query.get("model_id"),
            query.get("level"),
            query.get("kind"),
        )
        if (other := self.past_the_end(listing["total"], query["page"], query["page_size"])) is not None:
            return other
        filtered = any(query.get(k) for k in ("model_id", "level", "kind"))
        return self.render("activity.html", listing=listing, query=query, filtered=filtered)

    def settings(self) -> str:
        return self.render(
            "settings.html",
            settings=self.app.settings.get(),
            share=self.app.config.share,
            untracked=self.app.folders.untracked(),
            sharing=self.app.sharing.get(),
        )

    def sharing(self) -> str:
        return self.render(
            "sharing.html",
            sharing=self.app.sharing.get(),
            seen=request.remote_addr,
            # Without the port. An IPv6 address keeps its brackets.
            host=re.sub(r":[0-9]+$", "", request.host),
        )

    def help(self, name: str = "") -> str:
        """Also there before setup is finished, when it is needed most."""
        guide = self.guides.get(name)
        if guide is None:
            raise NotFound("There is no such guide.")
        return self.render("help.html", guide=guide, guides=self.guides, name=name)

    def help_image(self, file: str) -> Response:
        return send_from_directory(guides.folder() / "images", file)


def _with_args(**changes: object) -> str:
    """This page's address with some of the query changed. None removes."""
    args: dict[str, str] = {k: v for k, v in request.args.to_dict().items() if v}
    for key, value in changes.items():
        if value is None:
            args.pop(key, None)
        else:
            args[key] = str(value)
    return request.path + (f"?{urlencode(args)}" if args else "")


def register(app: Flask, container: Container, contract: Contract, auth: Auth) -> None:
    views = Pages(container, contract, auth)
    pages = Blueprint("pages", __name__)
    for rule, view in (
        ("/", views.index),
        ("/login", views.login),
        ("/setup", views.setup),
        ("/models", views.models),
        ("/previews/<int:preview_id>/fragment", views.preview),
        ("/models/<int:model_id>", views.model),
        ("/models/<int:model_id>/files/<int:file_id>", views.view),
        ("/downloads", views.downloads),
        ("/activity", views.activity),
        ("/settings", views.settings),
        ("/settings/sharing", views.sharing),
        ("/help", views.help),
        ("/help/<name>", views.help),
        ("/help/images/<file>", views.help_image),
    ):
        pages.add_url_rule(rule, view_func=view)
    app.register_blueprint(pages)

    app.jinja_env.trim_blocks = True
    app.jinja_env.lstrip_blocks = True
    app.add_template_filter(words.size, "size")
    app.add_template_filter(words.speed, "speed")
    app.add_template_test(viewer.viewable, "viewable")
    shared: dict[str, Any] = {
        "with_args": _with_args,
        "MODEL_STATUS": words.MODEL_STATUS,
        "FILE_STATUS": words.FILE_STATUS,
        "UNIT_STATUS": words.UNIT_STATUS,
        "KIND": words.KIND,
        "CATEGORY": words.CATEGORY,
        "PRIORITY": words.PRIORITY,
        "PAGE_SIZES": PAGE_SIZES,
        "COMMON_QUANTS": COMMON_QUANTS,
        "DEFAULT_QUANTS": DEFAULT_QUANTS,
        "ORDINALS": ORDINALS,
        "WEEKDAYS": words.WEEKDAYS,
        "day_set": words.day_set,
        "speed_rule": words.speed_rule,
    }
    # Globals, not context: imported macros see only these.
    cast("dict[str, Any]", app.jinja_env.globals).update(shared)
