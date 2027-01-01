"""What every source must do. Subclass it as Test... and provide the fixtures."""

from __future__ import annotations

import urllib.parse

import pytest

from lllmm.domain import FileGone, HashAlgo, InvalidRef, RepoGated, RepoNotFound
from lllmm.interfaces import Provider


class ProviderContract:
    """Fixtures to provide:

    provider: the implementation.
    repo: ID of a repo holding README.md, which is stored with its real size and hash.
    gated_repo: ID of a repo that can be listed but not downloaded from.
    renamed: (old ID, new ID) of a repo that was renamed.
    good_refs: list of (text, repo ID) pairs that parse_ref must accept.
    """

    def test_name_is_usable_as_a_folder(self, provider: Provider) -> None:
        assert provider.name.isalnum() and provider.name.islower()
        assert provider.name == provider.name

    def test_accepts_its_references(self, provider: Provider, good_refs: list[tuple[str, str]]) -> None:
        for text, repo_id in good_refs:
            assert provider.parse_ref(text) == repo_id, text

    @pytest.mark.parametrize(
        "text",
        ["", " ", "/", "a/", "/b", "../../etc", "a/..", "./a", "ftp://x/y/z", "https://example.com/a/b", "a/b\0"],
    )
    def test_refuses_other_references(self, provider: Provider, text: str) -> None:
        with pytest.raises(InvalidRef):
            provider.parse_ref(text)

    def test_describes_a_repo(self, provider: Provider, repo: str) -> None:
        info = provider.get_repo(repo)
        assert info.repo_id == repo
        assert info.upstream_id and info.commit
        assert info == provider.get_repo(repo)

    def test_lists_files_with_hashes(self, provider: Provider, repo: str) -> None:
        files = provider.list_files(repo, provider.get_repo(repo).commit)
        assert "README.md" in {f.path for f in files}
        assert len({f.path for f in files}) == len(files)
        for file in files:
            assert file.size >= 0
            assert not file.path.startswith("/")
            length = 64 if file.hash.algo is HashAlgo.SHA256 else 40
            assert len(file.hash.value) == length
            int(file.hash.value, 16)

    def test_gives_a_download_address(self, provider: Provider, repo: str) -> None:
        target = provider.resolve_download(repo, provider.get_repo(repo).commit, "README.md")
        assert urllib.parse.urlsplit(target.url).scheme in ("http", "https")

    def test_follows_a_rename(self, provider: Provider, renamed: tuple[str, str]) -> None:
        old, new = renamed
        assert provider.get_repo(old).repo_id == new
        assert provider.get_repo(old).upstream_id == provider.get_repo(new).upstream_id

    def test_unknown_repo(self, provider: Provider) -> None:
        with pytest.raises(RepoNotFound) as error:
            provider.get_repo("nobody/nothing")
        assert error.value.message

    def test_unknown_file(self, provider: Provider, repo: str) -> None:
        with pytest.raises(FileGone):
            provider.resolve_download(repo, provider.get_repo(repo).commit, "no/such.file")

    def test_gated_repo_can_be_listed_but_not_downloaded(self, provider: Provider, gated_repo: str) -> None:
        info = provider.get_repo(gated_repo)
        assert info.gated
        files = provider.list_files(gated_repo, info.commit)
        assert files
        assert all(f.hash.value == "" or set(f.hash.value) <= set("0123456789abcdef") for f in files)
        with pytest.raises(RepoGated):
            provider.resolve_download(gated_repo, info.commit, files[0].path)
