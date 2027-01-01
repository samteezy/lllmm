"""Hugging Face. Thin version: not written yet."""

from __future__ import annotations

from collections.abc import Callable

from lllmm.domain import DownloadTarget, RemoteFile, RepoInfo


class HuggingFace:
    name = "huggingface"

    def __init__(self, token: Callable[[], str | None], endpoint: str = "https://huggingface.co") -> None:
        self._token = token
        self._endpoint = endpoint

    def parse_ref(self, text: str) -> str:
        raise NotImplementedError

    def repo_url(self, repo_id: str) -> str:
        return f"{self._endpoint}/{repo_id}"

    def get_repo(self, repo_id: str) -> RepoInfo:
        raise NotImplementedError

    def list_files(self, repo_id: str, commit: str) -> list[RemoteFile]:
        raise NotImplementedError

    def resolve_download(self, repo_id: str, commit: str, path: str) -> DownloadTarget:
        raise NotImplementedError
