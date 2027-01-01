from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from lllmm.config import Config
from lllmm.container import Container, build
from tests.support.dummy import DummyProvider
from tests.support.fakehub import FakeHub


@pytest.fixture
def config(tmp_path: Path) -> Config:
    (tmp_path / "config").mkdir()
    (tmp_path / "share/llm").mkdir(parents=True)
    return Config(config_dir=tmp_path / "config", share=tmp_path / "share")


@pytest.fixture
def hub() -> Iterator[FakeHub]:
    with FakeHub() as hub:
        yield hub


@pytest.fixture
def source() -> DummyProvider:
    """Stands in for Hugging Face, with the recorded repos."""
    return DummyProvider("huggingface", recorded=True)


@pytest.fixture
def make_app(config: Config, source: DummyProvider) -> Iterator[Callable[[], Container]]:
    """Build a container. Calling it again gives a second one on the same files, as after a restart."""
    made: list[Container] = []

    def make() -> Container:
        made.append(build(config, {source.name: source}))
        return made[-1]

    yield make
    for app in made:
        app.stop()


@pytest.fixture
def app(make_app: Callable[[], Container]) -> Container:
    """Set up, with a folder chosen. Not started: call app.start() for jobs and downloads."""
    app = make_app()
    app.settings.update({"folder": "llm", "default_quants": [["Q4_K_M"]], "setup_complete": True})
    return app
