from __future__ import annotations

from lllmm.core.records import store_listing
from lllmm.domain import FileHash, HashAlgo, RemoteFile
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
