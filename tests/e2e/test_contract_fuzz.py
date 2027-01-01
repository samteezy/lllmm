"""Schemathesis sends generated requests, valid and invalid, to every operation of the contract."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import schemathesis
from hypothesis import HealthCheck, settings
from schemathesis.checks import not_a_server_error
from schemathesis.specs.openapi.checks import (
    content_type_conformance,
    negative_data_rejection,
    response_schema_conformance,
    status_code_conformance,
)

from lllmm.config import Config
from lllmm.container import build
from lllmm.web.app import create_app
from tests.support.dummy import DummyProvider
from tests.support.seed import seed

pytestmark = pytest.mark.contract
CHECKS = [
    not_a_server_error,
    status_code_conformance,
    content_type_conformance,
    response_schema_conformance,
    negative_data_rejection,
]


@pytest.fixture(scope="module")
def api(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    folder: Path = tmp_path_factory.mktemp("fuzz")
    (folder / "config").mkdir()
    (folder / "share/llm").mkdir(parents=True)
    source = DummyProvider("huggingface", recorded=True)
    container = build(Config(config_dir=folder / "config", share=folder / "share"), {source.name: source})
    container.settings.update({"folder": "llm", "default_quants": [["Q4_K_M"]], "setup_complete": True})
    seed(container, 12)
    container.start()
    yield schemathesis.openapi.from_wsgi("/openapi.json", with_document(create_app(container)))
    container.stop()


def with_document(app: Any) -> Any:
    """The app does not serve its contract, so the test puts it in front."""
    document = (Path(__file__).parents[2] / "contracts/openapi.json").read_bytes()

    def serve(environ: Any, start_response: Any) -> Any:
        if environ["PATH_INFO"] == "/openapi.json":
            start_response("200 OK", [("Content-Type", "application/json")])
            return [document]
        return app(environ, start_response)

    return serve


schema = schemathesis.pytest.from_fixture("api")


@schemathesis.hook
def map_path_parameters(context: Any, path_parameters: dict[str, Any] | None) -> dict[str, Any] | None:
    """Most generated IDs match nothing. Turn many of them into ones that exist."""
    if path_parameters:
        return {k: 1 + v % 12 if isinstance(v, int) and v > 0 else v for k, v in path_parameters.items()}
    return path_parameters


@schema.parametrize()
@settings(
    max_examples=40, deadline=None, derandomize=True,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much, HealthCheck.data_too_large],
)  # fmt: skip
def test_every_operation_keeps_to_the_contract(case: Any) -> None:
    case.call_and_validate(checks=CHECKS)
