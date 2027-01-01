from __future__ import annotations

import time
from collections import Counter

import pytest

from lllmm.core.classify import bundled_tables, classify, kind, missing_parts
from lllmm.domain import Category, ClassifiedFile, FileHash, HashAlgo, ModelKind, RemoteFile
from tests.support import listings

W, P, D, E, L, I, S, O = (
    Category.WEIGHTS,
    Category.MMPROJ,
    Category.DRAFT,
    Category.ENGRAM,
    Category.LORA,
    Category.IMATRIX,
    Category.SMALL,
    Category.OTHER,
)


def remote(path: str, size: int = 1000) -> RemoteFile:
    return RemoteFile(path, size, FileHash(HashAlgo.SHA256, "0" * 64))


def one(path: str, size: int = 1000) -> ClassifiedFile:
    return classify([remote(path, size)])[0]


def recorded(repo: str) -> dict[str, ClassifiedFile]:
    return {f.file.path: f for f in classify(listings.files(repo))}


# repo: (kind, how many files of each category, quants of the weights, number of incomplete sets)
LISTINGS: dict[str, tuple[ModelKind, dict[Category, int], str, int]] = {
    "AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF": (
        ModelKind.GGUF,
        {W: 6, L: 1, S: 3, O: 3},
        "IQ3_M IQ4_XS Q4_K_M Q5_K_M Q6_K Q8_0",
        0,
    ),
    "AtomicChat/Qwen4-35B-A3B-Pi-LoRA": (
        ModelKind.GGUF,
        {W: 7, L: 3, S: 7, O: 2},
        "IQ1 IQ2 IQ4_XS Q4 Q6_K",
        0,
    ),
    "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF": (
        ModelKind.GGUF,
        {W: 8, P: 1, E: 2, S: 12, O: 6},
        "IQ2_S IQ3_S IQ3_XXS Q2_K_XL Q3_K Q3_K_XL Q3_K_XXS Q4_K_S",
        0,
    ),
    "Kawon/llama3.1-food-finetune_v14_r8": (ModelKind.LORA, {L: 2, S: 2, O: 5}, "", 0),
    "Qwen/Qwen3-8B": (ModelKind.SAFETENSORS, {W: 5, S: 10}, "", 0),
    "TheBloke/goliath-120b-GGUF": (
        ModelKind.GGUF,
        {W: 24, S: 6},
        "Q2_K Q3_K_L Q3_K_M Q3_K_S Q4_0 Q4_K_M Q4_K_S Q5_0 Q5_K_M Q5_K_S Q6_K Q8_0",
        0,
    ),
    "bartowski/Llama-3.3-70B-Instruct-GGUF": (
        ModelKind.GGUF,
        {W: 38, I: 1, S: 2},
        "F16 IQ1_M IQ2_M IQ2_S IQ2_XS IQ2_XXS IQ3_M IQ3_XS IQ3_XXS IQ4_NL IQ4_XS Q2_K Q2_K_L Q3_K_L Q3_K_M "
        "Q3_K_S Q3_K_XL Q4_0 Q4_0_4_4 Q4_0_4_8 Q4_0_8_8 Q4_K_L Q4_K_M Q4_K_S Q5_K_L Q5_K_M Q5_K_S Q6_K "
        "Q6_K_L Q8_0",
        0,
    ),
    "facebook/Meta-SecAlign-8B": (ModelKind.LORA, {L: 2, S: 5}, "", 0),
    "ggml-org/LoRA-Qwen2.5-7B-Instruct-abliterated-v3-F16-GGUF": (ModelKind.LORA, {L: 1, S: 2}, "", 0),
    "ggml-org/Qwen3.8-27B-GGUF": (
        ModelKind.GGUF,
        {W: 4, P: 2, D: 6, S: 2, O: 2},
        "BF16 NVFP4 Q4_K_M Q8_0",
        0,
    ),
    "ggml-org/gpt-oss-20b-GGUF": (ModelKind.GGUF, {W: 1, D: 2, S: 2, O: 2}, "MXFP4", 0),
    "joshuaswarren/SelfForge-35B": (
        ModelKind.GGUF,
        {W: 39, L: 12, S: 38, O: 1},
        "IQ1_M IQ1_S IQ2_S IQ2_XS Q4_K_M Q6_K Q8_0",
        0,
    ),
    "magnitudedev/Qwen3.5-4B-DFlash-GGUF": (ModelKind.GGUF, {W: 1, S: 2}, "Q8_0", 0),
    "meta-llama/Llama-3.3-70B-Instruct": (ModelKind.SAFETENSORS, {W: 38, S: 14, O: 1}, "", 0),
    "mradermacher/Llama-3.3-70B-Instruct-GGUF": (
        ModelKind.GGUF,
        {W: 13, S: 2},
        "IQ4_XS Q2_K Q3_K_L Q3_K_M Q3_K_S Q4_K_M Q4_K_S Q5_K_M Q5_K_S Q6_K Q8_0",
        0,
    ),
    "openai/gpt-oss-20b": (ModelKind.SAFETENSORS, {W: 5, S: 13}, "", 0),
    "stlussea/sydney-qwen3-8b-lora": (ModelKind.GGUF, {W: 4, L: 2, S: 7, O: 1}, "F16 Q4_K_M Q5_K_M Q8_0", 0),
    "unsloth/DeepSeek-V4.1-Flash-1214-GGUF": (
        ModelKind.GGUF,
        {P: 2, D: 2, E: 6, I: 1},
        "BF16 Q8_0 UD-IQ1_M UD-IQ1_S UD-IQ2_XXS UD-IQ3_S UD-IQ3_XXS UD-Q2_K_XL UD-Q3_K_XL UD-Q4_K_XL "
        "UD-Q8_K_XL",
        0,
    ),
    "unsloth/Qwen3-Coder-Next-GGUF": (
        ModelKind.GGUF,
        {I: 1},
        "BF16 IQ4_NL IQ4_XS MXFP4_MOE Q2_K Q2_K_L Q3_K_M Q3_K_S Q4_0 Q4_1 Q4_K_M Q4_K_S Q5_K_M Q5_K_S Q6_K "
        "Q8_0 UD-IQ1_M UD-IQ1_S UD-IQ2_M UD-IQ2_XXS UD-IQ3_S UD-IQ3_XXS UD-IQ4_NL UD-IQ4_XS UD-Q2_K_XL "
        "UD-Q3_K_M UD-Q3_K_S UD-Q3_K_XL UD-Q4_K_M UD-Q4_K_S UD-Q4_K_XL UD-Q5_K_M UD-Q5_K_S UD-Q5_K_XL "
        "UD-Q6_K UD-Q6_K_XL UD-Q8_K_XL UD-TQ1_0",
        0,
    ),
    "unsloth/Qwen3.8-Flash-Next-GGUF": (
        ModelKind.GGUF,
        {P: 2, D: 7, E: 4, I: 1},
        "BF16 Q8_0 UD-IQ1_M UD-IQ1_S UD-IQ2_XS UD-IQ3_XXS UD-IQ4_XS UD-Q2_0 UD-Q2_K_XL UD-Q3_K_XL "
        "UD-Q4_K_XL UD-Q5_K_XL UD-Q6_K_XL",
        0,
    ),
    "unsloth/Qwen4-35B-A3B-GGUF": (
        ModelKind.GGUF,
        {P: 3, D: 7, E: 4, I: 1},
        "BF16 Q8_0 UD-IQ1_M UD-IQ1_S UD-IQ2_M UD-IQ2_S UD-IQ2_XS UD-IQ2_XXS UD-IQ3_S UD-IQ3_XXS UD-IQ4_NL "
        "UD-IQ4_XS UD-Q2_K_XL UD-Q3_K_XL UD-Q4_K_M UD-Q4_K_S UD-Q4_K_XL UD-Q5_K_M UD-Q5_K_S UD-Q5_K_XL "
        "UD-Q6_K UD-Q6_K_XL UD-Q8_K_XL",
        0,
    ),
    "unsloth/gemma-3-4b-it-GGUF": (
        ModelKind.GGUF,
        {P: 3, I: 1},
        "BF16 IQ4_NL IQ4_XS Q2_K Q2_K_L Q3_K_M Q3_K_S Q4_0 Q4_1 Q4_K_M Q4_K_S Q5_K_M Q5_K_S Q6_K Q8_0 "
        "UD-IQ1_M UD-IQ1_S UD-IQ2_M UD-IQ2_XXS UD-IQ3_XXS UD-Q2_K_XL UD-Q3_K_XL UD-Q4_K_XL UD-Q5_K_XL "
        "UD-Q6_K_XL UD-Q8_K_XL",
        0,
    ),
}
# For the largest repos only the categories that can go wrong are counted.
PARTLY = {name for name in LISTINGS if name.startswith("unsloth/")}


def test_every_recording_is_covered() -> None:
    assert sorted(LISTINGS) == listings.REPOS


@pytest.mark.parametrize("repo", sorted(LISTINGS))
def test_recorded_listing(repo: str) -> None:
    files = classify(listings.files(repo))
    expected_kind, categories, quants, incomplete = LISTINGS[repo]
    counts = Counter(f.category for f in files)
    if repo in PARTLY:
        counts = Counter({c: n for c, n in counts.items() if c in categories})
    assert counts == categories
    assert sorted({f.quant for f in files if f.category is W and f.quant}) == sorted(quants.split())
    assert kind(files) is expected_kind
    assert len(missing_parts(files)) == incomplete
    assert all(f.unit_key for f in files)


def test_one_variant_across_the_quants_of_a_repo() -> None:
    for repo in (
        "unsloth/Qwen3-Coder-Next-GGUF",
        "unsloth/Qwen4-35B-A3B-GGUF",
        "unsloth/Qwen3.8-Flash-Next-GGUF",
        "bartowski/Llama-3.3-70B-Instruct-GGUF",
        "mradermacher/Llama-3.3-70B-Instruct-GGUF",
        "TheBloke/goliath-120b-GGUF",
        "unsloth/gemma-3-4b-it-GGUF",
    ):
        assert len({f.variant for f in recorded(repo).values() if f.category is W}) == 1, repo


def test_several_models_in_one_repo() -> None:
    files = recorded("joshuaswarren/SelfForge-35B")
    assert {f.variant for f in files.values() if f.quant == "Q4_K_M"} == {
        "SelfForge-35B-Gen6",
        "SelfForge-35B-Gen8.1",
        "SelfForge-35B-gen3.2",
        "SelfForge-35B-gen4",
    }
    assert files["gen8.2/mlx/adapters.safetensors"].unit_key == "adapter:gen8.2/mlx"
    assert files["gen8.2/mlx/adapter_config.json"].category is L
    assert files["SelfForge-35B-gen4-F16-LoRA.gguf"].category is L
    assert files["gen8.2/SHA256SUMS"].category is O
    mlx = files["SelfForge-35B-gen4-MLX-4bit/config.json"]
    assert mlx.unit_key == "safetensors:SelfForge-35B-gen4-MLX-4bit"


def test_split_sets_and_the_tables_beside_them() -> None:
    files = recorded("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF")
    first = files["Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf"]
    assert (first.part_index, first.part_count, first.quant) == (1, 2, "Q4_K_S")
    # The part that is not there is the table, which the repo holds once for all quants.
    assert first.unit_key not in missing_parts(list(files.values()))
    table = files["ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"]
    assert (table.category, table.quant) == (E, "Q8_0")
    assert files["mtp-patch/mtp-patch-20261207.bin"].category is O


@pytest.mark.parametrize(
    ("path", "category", "quant"),
    [
        ("engram/m-engram-MXFP8.gguf_file", E, "MXFP8"),
        ("m-engram-BF16.gguf_file", E, "BF16"),
        ("tables/m.ngram.Q5_1.gguf_file", E, "Q5_1"),
        ("ngram/m-IQ4_NL.gguf", E, "IQ4_NL"),
        ("engram/README.md", S, None),
        ("engram/set_split.py", S, None),
        ("imatrix_unsloth.gguf_file", I, None),
        ("something.gguf_file", O, None),
        ("My-Engram-7B-Q4_K_M.gguf", W, "Q4_K_M"),
    ],
)
def test_engram_tables(path: str, category: Category, quant: str | None) -> None:
    found = one(path)
    assert (found.category, found.quant) == (category, quant)


def test_copies_of_a_table_are_units_of_one_variant() -> None:
    root, folder = classify([remote("m-engram-Q8_0.gguf_file"), remote("engram/m-engram-Q8_0.gguf_file")])
    assert root.variant == folder.variant and root.unit_key != folder.unit_key


@pytest.mark.parametrize(
    ("repo", "parts"),
    [
        ("unsloth/Qwen4-35B-A3B-GGUF", {"UD-Q4_K_XL": 2, "BF16": 3}),
        ("unsloth/Qwen3.8-Flash-Next-GGUF", {"UD-Q4_K_XL": 4, "Q8_0": 3, "BF16": 3}),
        ("unsloth/DeepSeek-V4.1-Flash-1214-GGUF", {"UD-IQ3_S": 8, "UD-Q4_K_XL": 8, "UD-Q8_K_XL": 8}),
    ],
)
def test_the_table_inside_each_quant_is_found(repo: str, parts: dict[str, int]) -> None:
    files = recorded(repo)
    found = [files[path] for path in bundled_tables(list(files.values()))]
    assert sorted(f.quant or "" for f in found) == sorted({f.quant or "" for f in files.values() if f.category is W})
    assert parts.items() <= {f.quant: f.part_index for f in found}.items()


def test_only_a_table_kept_apart_stands_in_for_a_part() -> None:
    def missing(*files: RemoteFile) -> list[list[int]]:
        return list(missing_parts(classify(files)).values())

    table = remote("ngram/m-Q8_0.gguf", 500)
    assert missing(remote("m-Q4_0-00001-of-00002.gguf"), table) == []
    assert missing(remote("m-Q4_0-00001-of-00002.gguf")) == [[2]]
    assert missing(remote("m-Q4_0-00002-of-00002.gguf"), table) == [[1]]
    assert missing(remote("m-Q4_0-00001-of-00003.gguf"), table) == [[2, 3]]
    # Another quant brings its own table, so here the part really is missing.
    whole = (remote("m-Q8_0-00001-of-00002.gguf"), remote("m-Q8_0-00002-of-00002.gguf", 500))
    assert missing(remote("m-Q4_0-00001-of-00002.gguf"), *whole, table) == [[2]]


def test_lettered_and_part_of_splits() -> None:
    goliath = recorded("TheBloke/goliath-120b-GGUF")
    parts = [goliath[f"goliath-120b.Q8_0.gguf-split-{x}"] for x in "abc"]
    assert len({f.unit_key for f in parts}) == 1
    assert [(f.part_index, f.part_count) for f in parts] == [(1, 3), (2, 3), (3, 3)]
    part = recorded("mradermacher/Llama-3.3-70B-Instruct-GGUF")["Llama-3.3-70B-Instruct.Q6_K.gguf.part2of2"]
    assert (part.quant, part.part_index, part.part_count) == ("Q6_K", 2, 2)


def test_drafts_projectors_and_calibration() -> None:
    flash = recorded("unsloth/Qwen3.8-Flash-Next-GGUF")
    plain = flash["mtp-Qwen3.8-Flash-Next-Q8_0.gguf"]
    copy = flash["MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf"]
    shared = flash["MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"]
    assert plain.variant == copy.variant != shared.variant
    assert plain.unit_key != copy.unit_key and "@" not in plain.unit_key
    assert flash["imatrix_unsloth.gguf_file"].category is I
    assert flash["engram/Qwen3.8-Flash-Next-engram-Q8_0.gguf_file"].category is E
    assert recorded("unsloth/gemma-3-4b-it-GGUF")["imatrix_unsloth.dat"].category is I
    llama = recorded("bartowski/Llama-3.3-70B-Instruct-GGUF")
    assert llama["Llama-3.3-70B-Instruct.imatrix"].category is I


def test_training_leftovers_and_extra_copies() -> None:
    food = recorded("Kawon/llama3.1-food-finetune_v14_r8")
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "training_args.bin", "trainer_state.json"):
        assert food[name].category is O, name
    oss = recorded("openai/gpt-oss-20b")
    assert oss["metal/model.bin"].unit_key == "bin:metal"
    assert oss["original/model.safetensors"].unit_key == oss["original/config.json"].unit_key
    assert oss["config.json"].unit_key == oss["model.safetensors.index.json"].unit_key == "safetensors:"
    assert oss["tokenizer.json"].unit_key == "small"


@pytest.mark.parametrize(
    ("path", "category", "quant"),
    [
        ("model.Q4_K_M.gguf", W, "Q4_K_M"),
        ("model.i1-Q4_K_M.gguf", W, "Q4_K_M"),
        ("model-ud-q4_k_xl.gguf", W, "UD-Q4_K_XL"),
        ("model-UD_Q4_K_M.gguf", W, "UD-Q4_K_M"),
        ("model-UD-TQ1_0.gguf", W, "UD-TQ1_0"),
        ("model-q4_k_m_v2.gguf", W, "Q4_K_M"),
        ("Q5_K_M/model.gguf", W, "Q5_K_M"),
        ("Qwen2.5-7B.gguf", W, None),
        ("model-imatrix-Q4_K_M.gguf", W, "Q4_K_M"),
        ("imatrix.gguf", I, None),
        ("model-imatrix.dat", I, None),
        ("model.mmproj-f16.gguf", P, "F16"),
        ("MTP/model-Q8_0.gguf", D, "Q8_0"),
        ("EAGLE3-model-Q8_0.gguf", D, "Q8_0"),
        ("Model-MTP-Q8_0.gguf", W, "Q8_0"),
        ("adapters/style.gguf", L, None),
        ("checkpoint-500/adapter_model.safetensors", O, None),
        ("pytorch_lora_weights.safetensors", L, None),
        ("pytorch_model-00001-of-00002.bin", W, None),
        ("model.onnx", O, None),
        ("weights.pt", O, None),
        (".gitattributes", S, None),
        ("LICENSE", S, None),
        ("MTP/DFLASH_NOTICE", S, None),
        ("convert.log", O, None),
        ("", O, None),
        (".gguf", W, None),
        ("a//b/.safetensors", W, None),
    ],
)
def test_odd_names(path: str, category: Category, quant: str | None) -> None:
    item = one(path, 0)
    assert (item.category, item.quant) == (category, quant)


def test_large_text_files_are_not_small() -> None:
    assert one("data.json", 200_000_000).category is O


def test_several_quants_of_a_lora_name_are_a_merged_model() -> None:
    paths = ("Story-LoRA-Q4_K_M.gguf", "Story-LoRA-Q8_0.gguf", "x-lora.gguf")
    files = classify([remote(p) for p in paths])
    assert [f.category for f in files] == [W, W, L]
    assert files[2].unit_key != files[0].unit_key


def test_overrides_change_type_and_grouping() -> None:
    files = classify(
        [remote("ngram/m-Q8_0.gguf"), remote("m-Q4_K_M.gguf")],
        {"ngram/m-Q8_0.gguf": W, "m-Q4_K_M.gguf": O},
    )
    assert [(f.category, f.quant) for f in files] == [(W, "Q8_0"), (O, None)]
    assert files[1].unit_key == "other:m-Q4_K_M.gguf"


def test_unit_key_survives_a_different_number_of_parts() -> None:
    single = one("m-Q8_0.gguf").unit_key
    assert one("m-Q8_0-00001-of-00003.gguf").unit_key == single
    assert one("Q8_0/m-Q8_0-00002-of-00002.gguf").unit_key == single
    assert one("m-Q8_0.gguf-split-a").unit_key == single
    assert one("model.safetensors").unit_key == one("model-00001-of-00002.safetensors").unit_key


def test_copies_of_one_quant_are_separate_units() -> None:
    files = classify(
        [remote("m-Q8_0.gguf"), remote("m-Q8_0-00001-of-00002.gguf"), remote("m-Q8_0-00002-of-00002.gguf")]
    )
    assert files[1].unit_key == files[2].unit_key != files[0].unit_key


def test_a_split_copy_in_the_same_folder_is_marked() -> None:
    files = classify([remote("m-Q8_0.gguf"), remote("m-Q8_0.gguf.part1of2"), remote("m-Q8_0.gguf.part2of2")])
    assert files[1].unit_key == f"{files[0].unit_key}@#split"


def test_extra_weight_families_are_units_of_their_own() -> None:
    files = classify(
        [
            remote("model.safetensors"),
            remote("pytorch_model.bin"),
            remote("pytorch_model.bin.index.json"),
            remote("consolidated.safetensors"),
            remote("config.json"),
        ]
    )
    assert [f.unit_key for f in files] == ["safetensors:", "bin:", "bin:", "consolidated:", "safetensors:"]


@pytest.mark.parametrize(
    ("paths", "missing"),
    [
        (["m-Q8_0-00001-of-00003.gguf", "m-Q8_0-00003-of-00003.gguf"], [2]),
        (["m.gguf-split-b"], [1]),
        (["m.gguf-split-a"], [2]),
        (["model-00000-of-00002.safetensors", "model-00002-of-00002.safetensors"], [1]),
        # A leftover of an older split does not spoil a complete one.
        (["m-00001-of-00001.gguf", "m-00001-of-00002.gguf"], None),
        (["m-00001-of-00002.gguf", "m-00002-of-00002.gguf", "m-00001-of-00003.gguf"], None),
    ],
)
def test_missing_parts(paths: list[str], missing: list[int] | None) -> None:
    found = missing_parts(classify([remote(p) for p in paths]))
    assert list(found.values()) == ([] if missing is None else [missing])


def test_kind_of_unusual_repos() -> None:
    assert kind(classify([remote("mtp-m-Q8_0.gguf")])) is ModelKind.GGUF
    assert kind(classify([remote("model.safetensors"), remote("mmproj-F16.gguf")])) is ModelKind.SAFETENSORS
    assert kind(classify([remote("model.onnx")])) is ModelKind.OTHER
    assert kind([]) is ModelKind.OTHER


def test_a_part_count_from_a_file_name_is_not_trusted() -> None:
    files = classify([remote(f"x{n}-Q4_K_M-000001-of-999999.gguf") for n in range(40)])
    started = time.process_time()
    missing = missing_parts(files)
    assert time.process_time() - started < 1
    assert len(missing) == 40
    assert all(parts == list(range(2, 13)) for parts in missing.values())
    endless = "x.gguf.part1of" + "9" * 5000
    assert classify([remote(endless)])[0].part_count is None
