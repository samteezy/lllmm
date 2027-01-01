from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from lllmm.config import Config
from lllmm.container import Container, build
from lllmm.domain import InvalidInput
from lllmm.services.settings import DEFAULTS


def test_defaults(make_app: Callable[[], Container]) -> None:
    settings = make_app().settings.get()
    assert {k: settings[k] for k in DEFAULTS} == DEFAULTS  # type: ignore[literal-required]
    assert settings["token"] == {"set": False, "source": None}


def test_quants_are_tidied(app: Container) -> None:
    settings = app.settings.update(
        {"default_quants": [["ud-q4_k_m", "Q4_K_M", "q4_k_m"]], "mmproj_preference": ["f16"], "engram_preference": ["bf16"]}
    )
    assert settings["default_quants"] == [["UD-Q4_K_M", "Q4_K_M"]]
    assert settings["mmproj_preference"] == ["F16"]
    assert settings["engram_preference"] == ["BF16"]


def test_listeners_hear_only_about_changes(app: Container) -> None:
    heard: list[set[str]] = []
    app.settings.on_change.append(heard.append)  # type: ignore[attr-defined]
    app.settings.update({"parallel_downloads": 2, "quota_bytes": 5})
    app.settings.update({"quota_bytes": 5})
    assert heard == [{"quota_bytes"}]


def test_token_is_never_returned(app: Container) -> None:
    settings = app.settings.update({"hf_token": " hf_secret "})
    assert settings["token"] == {"set": True, "source": "settings"}
    assert "hf_secret" not in repr(settings) + repr(app.activity.listing(1, 50, None, None, None))
    assert app.settings.token() == "hf_secret"  # type: ignore[attr-defined]
    assert app.settings.update({"hf_token": None})["token"]["set"] is False
    for bad in ("two words", "line\nbreak", "ümlaut"):
        with pytest.raises(InvalidInput):
            app.settings.update({"hf_token": bad})


def test_token_from_the_environment_wins(config: Config) -> None:
    app = build(replace(config, hf_token="hf_env"), {})
    assert app.settings.get()["token"] == {"set": True, "source": "environment"}
    with pytest.raises(InvalidInput):
        app.settings.update({"hf_token": "hf_other"})
    assert "hf_env" not in repr(app.config)
    app.stop()


@pytest.mark.parametrize("folder", ["../outside", "nowhere", "link", "a\0b", "x" * 5000, "\ud800"])
def test_refuses_folders_outside_the_share(app: Container, tmp_path: Path, folder: str) -> None:
    (tmp_path / "outside").mkdir()
    (app.config.share / "link").symlink_to(tmp_path / "outside")
    with pytest.raises(InvalidInput):
        app.settings.update({"folder": folder})
    assert app.settings.get()["folder"] == "llm"


def test_folder_is_needed_for_setup(make_app: Callable[[], Container]) -> None:
    app = make_app()
    with pytest.raises(InvalidInput):
        app.settings.update({"setup_complete": True})
    assert app.settings.update({"folder": "/", "setup_complete": True})["folder"] == ""
    assert app.storage.state().ready
    with pytest.raises(InvalidInput):
        app.settings.update({"folder": None})


@pytest.mark.skipif(os.getuid() == 0, reason="root can write everywhere")
def test_folder_must_be_writable(app: Container) -> None:
    locked = app.config.share / "locked"
    locked.mkdir(mode=0o555)
    with pytest.raises(InvalidInput, match="as user"):
        app.settings.update({"folder": "locked"})


def test_a_new_folder_holds_downloads_only_if_there_are_models(app: Container) -> None:
    (app.config.share / "other").mkdir()
    app.settings.update({"folder": "other"})
    assert not app.db.get_setting("rescan_needed")
    app.db.execute(
        "INSERT INTO models (provider, repo_id, kind, position, added_at) VALUES ('huggingface', 'a/b', 'gguf', 1, '')"
    )
    app.settings.update({"folder": "llm"})
    assert app.db.get_setting("rescan_needed")


def test_browsing(app: Container) -> None:
    for name in ("b", "A/inner", "@eaDir", "#recycle", ".hidden"):
        (app.config.share / name).mkdir(parents=True)
    (app.config.share / "file.txt").touch()
    top = app.folders.browse("")
    assert (top["path"], top["parent"], top["writable"]) == ("", None, True)
    assert [f["name"] for f in top["folders"]] == ["A", "b", "llm"]
    inner = app.folders.browse("A/inner")
    assert (inner["path"], inner["parent"], inner["folders"]) == ("A/inner", "A", [])
    with pytest.raises(InvalidInput):
        app.folders.browse("../..")


def test_config_from_environment() -> None:
    config = Config.from_env(
        {"LLLMM_HOSTS": "Nas.Example , other", "HF_TOKEN": " ", "LLLMM_PASSWORD": "", "HF_ENDPOINT": "http://x/"}
    )
    assert config.hosts == ("nas.example", "other")
    assert (config.hf_token, config.password, config.hf_endpoint, config.port) == (None, None, "http://x", 8484)
