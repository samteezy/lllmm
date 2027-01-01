from __future__ import annotations

from lllmm.core.records import choose_exactly, create_model, drop_quant, find_model, store_listing
from lllmm.domain import FileHash, HashAlgo, RemoteFile, RepoInfo
from tests.support.seed import seed


def test_a_hidden_hash_does_not_replace_a_known_one(app) -> None:  # type: ignore[no-untyped-def]
    seed(app, 1)
    model_id = app.db.scalar("SELECT id FROM models")

    def listing(digest: str) -> list[RemoteFile]:
        return [RemoteFile("model.safetensors", 5, FileHash(HashAlgo.SHA256, digest))]

    def stored() -> str:
        return app.db.scalar(
            "SELECT hash FROM files WHERE model_id = ? AND path = 'model.safetensors'", (model_id,)
        )

    store_listing(app.db, model_id, listing("a" * 64))
    store_listing(app.db, model_id, listing(""))
    assert stored() == "a" * 64
    store_listing(app.db, model_id, listing("b" * 64))
    assert stored() == "b" * 64


def test_dropping_a_quant_never_leaves_a_list_that_chose_it() -> None:
    wanted = [["Q4_K_M"], ["UD-Q8_0", "Q8_0"]]
    assert drop_quant(wanted, "q4_k_m") == [["UD-Q8_0", "Q8_0"]]
    assert drop_quant(wanted, "Q8_0") == [["Q4_K_M"], ["UD-Q8_0"]]


def test_a_model_is_found_by_either_name(app) -> None:  # type: ignore[no-untyped-def]
    info = RepoInfo("acme/model", "id-1", "c1")
    files = [RemoteFile("m-Q4_K_M.gguf", 5, FileHash(HashAlgo.SHA256, "a" * 64))]
    model_id = create_model(app.db, app.settings, "huggingface", info, files, "normal")
    assert find_model(app.db, "huggingface", "ACME/Model", "other") == model_id
    assert find_model(app.db, "huggingface", "acme/renamed", "id-1") == model_id
    assert find_model(app.db, "elsewhere", "acme/model", "id-1") is None
    assert app.db.scalar("SELECT commit_sha FROM models") == "c1"


def test_exact_choice_of_everything_and_of_nothing(app) -> None:  # type: ignore[no-untyped-def]
    files = [
        RemoteFile(name, 5, FileHash(HashAlgo.SHA256, "a" * 64))
        for name in ("m-Q4_K_M.gguf", "m-Q8_0.gguf", "mmproj-F16.gguf")
    ]
    model_id = create_model(app.db, app.settings, "huggingface", RepoInfo("a/b", "1", "c"), files, "normal")

    def picked() -> set[str]:
        return {r["path"] for r in app.db.all("SELECT path FROM files WHERE selected")}

    choose_exactly(app.db, app.settings, model_id, {"m-Q8_0.gguf", "m-Q4_K_M.gguf", "mmproj-F16.gguf"})
    assert picked() == {"m-Q8_0.gguf", "m-Q4_K_M.gguf", "mmproj-F16.gguf"}
    choose_exactly(app.db, app.settings, model_id, set())
    assert picked() == set()
