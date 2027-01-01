from __future__ import annotations

import pytest

from tests.support.dummy import DummyProvider
from tests.support.provider_contract import ProviderContract


class TestDummy(ProviderContract):
    @pytest.fixture
    def provider(self) -> DummyProvider:
        dummy = DummyProvider()
        dummy.put("owner/repo", {"README.md": b"hello", "a/b.gguf": b"x" * 5000})
        dummy.put("owner/gated", {"model.gguf": b"y" * 5000}, gated=True)
        dummy.renames["owner/old"] = "owner/repo"
        return dummy

    @pytest.fixture
    def repo(self) -> str:
        return "owner/repo"

    @pytest.fixture
    def gated_repo(self) -> str:
        return "owner/gated"

    @pytest.fixture
    def renamed(self) -> tuple[str, str]:
        return "owner/old", "owner/repo"

    @pytest.fixture
    def good_refs(self) -> list[tuple[str, str]]:
        return [("a/b", "a/b"), (" dummy://a/b ", "a/b")]
