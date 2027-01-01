from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import pytest

from lllmm.core.classify import classify
from lllmm.core.selection import _matcher, select  # pyright: ignore[reportPrivateUsage]
from lllmm.domain import Category, ClassifiedFile, FileHash, HashAlgo, RemoteFile
from lllmm.interfaces import Selection, SelectionRules
from tests.support import listings

RULES = SelectionRules(
    wanted=(("UD-Q4_K_M", "Q4_K_M"), ("Q8_0",)),
    mmproj=("F16", "BF16", "Q8_0"),
    draft=("Q8_0", "BF16", "F16"),
    engram=("Q8_0", "BF16"),
)
MODEL_FILES = (Category.WEIGHTS, Category.MMPROJ, Category.DRAFT, Category.ENGRAM, Category.LORA)


def parts(pattern: str, count: int) -> list[str]:
    return [pattern.format(f"{i:05}-of-{count:05}") for i in range(1, count + 1)]


# repo: (weights, projectors, drafts and adapters selected; total bytes of everything selected; problem)
EXPECTED: dict[str, tuple[list[str], int, str | None]] = {
    "AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF": (
        [
            "LFM2.5-24B-A2B-Uncensored-AD-Q4_K_M.gguf",
            "LFM2.5-24B-A2B-Uncensored-AD-Q8_0.gguf",
            "lora/LFM2.5-24B-A2B-Uncensored-LoRA.gguf",
        ],
        41123581418,
        None,
    ),
    "AtomicChat/Qwen4-35B-A3B-Pi-LoRA": (
        ["adapter.gguf", "adapter_config.json", "adapter_model.safetensors"],
        689955,
        "no_quant_match",
    ),
    "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF": (
        [],
        290356,  # README and other small files
        "no_quant_match",
    ),
    "Kawon/llama3.1-food-finetune_v14_r8": (
        ["adapter_config.json", "adapter_model.safetensors"],
        18907222,
        None,
    ),
    "Qwen/Qwen3-8B": (parts("model-{}.safetensors", 5), 16397461266, None),
    "TheBloke/goliath-120b-GGUF": (
        [f"goliath-120b.Q4_K_M.gguf-split-{x}" for x in "ab"]
        + [f"goliath-120b.Q8_0.gguf-split-{x}" for x in "abc"],
        195753154354,
        None,
    ),
    "bartowski/Llama-3.3-70B-Instruct-GGUF": (
        ["Llama-3.3-70B-Instruct-Q4_K_M.gguf"]
        + parts("Llama-3.3-70B-Instruct-Q8_0/Llama-3.3-70B-Instruct-Q8_0-{}.gguf", 2),
        117495489827,
        None,
    ),
    "facebook/Meta-SecAlign-8B": (["adapter_config.json", "adapter_model.safetensors"], 290211649, None),
    "ggml-org/LoRA-Qwen2.5-7B-Instruct-abliterated-v3-F16-GGUF": (
        ["LoRA-Qwen2.5-7B-Instruct-abliterated-v3-f16.gguf"],
        363658173,
        None,
    ),
    "ggml-org/Qwen3.8-27B-GGUF": (
        [
            "Qwen3.8-27B-Q4_K_M.gguf",
            "Qwen3.8-27B-Q8_0.gguf",
            "dflash-Qwen3.8-27B-Q8_0.gguf",
            "mmproj-Qwen3.8-27B-BF16.gguf",
            "mtp-Qwen3.8-27B-Q8_0.gguf",
        ],
        54151007708,
        None,
    ),
    "ggml-org/gpt-oss-20b-GGUF": ([], 2245, "no_quant_match"),
    "joshuaswarren/SelfForge-35B": (
        [
            "SelfForge-35B-Gen6-F16-LoRA.gguf",
            "SelfForge-35B-Gen8.1-F16-LoRA.gguf",
            "SelfForge-35B-Gen8.2-F16-LoRA.gguf",
            "SelfForge-35B-gen4-F16-LoRA.gguf",
            *(
                f"{folder}{name}"
                for folder in ("", "gen8.1/", "gen8.2/")
                for name in ("adapter_config.json", "adapter_model.safetensors")
            ),
            "gen8.2/mlx/adapter_config.json",
            "gen8.2/mlx/adapters.safetensors",
        ],
        916836489,
        "ambiguous_quant",
    ),
    "magnitudedev/Qwen3.5-4B-DFlash-GGUF": (["Qwen3.5-4B-DFlash-Q8_0.gguf"], 685137105, None),
    "meta-llama/Llama-3.3-70B-Instruct": (parts("model-{}.safetensors", 30), 141124876012, None),
    "mradermacher/Llama-3.3-70B-Instruct-GGUF": (
        [
            "Llama-3.3-70B-Instruct.Q4_K_M.gguf",
            "Llama-3.3-70B-Instruct.Q8_0.gguf.part1of2",
            "Llama-3.3-70B-Instruct.Q8_0.gguf.part2of2",
        ],
        117495475172,
        None,
    ),
    "openai/gpt-oss-20b": (
        [f"model-{i:05}-of-00002.safetensors" for i in range(3)],
        13789264674,
        None,
    ),
    "stlussea/sydney-qwen3-8b-lora": (
        [
            "adapter_config.json",
            "adapter_model.safetensors",
            "sydney-v19v9-Q4_K_M.gguf",
            "sydney-v19v9-Q8_0.gguf",
        ],
        13923430821,
        None,
    ),
    "unsloth/DeepSeek-V4.1-Flash-1214-GGUF": (
        parts("Q8_0/DeepSeek-V4.1-Flash-1214-Q8_0-{}.gguf", 9)
        + ["dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf", "mmproj-F16.gguf"],
        523468893693,
        None,
    ),
    "unsloth/Qwen3-Coder-Next-GGUF": (
        ["Qwen3-Coder-Next-UD-Q4_K_M.gguf"]
        + parts("Q8_0/Qwen3-Coder-Next-Q8_0-{}.gguf", 3),
        134113328798,
        None,
    ),
    "unsloth/Qwen3.8-Flash-Next-GGUF": (
        parts("Q8_0/Qwen3.8-Flash-Next-Q8_0-{}.gguf", 6)
        + [
            "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
            "mmproj-F16.gguf",
            "mtp-Qwen3.8-Flash-Next-Q8_0.gguf",
        ],
        196053115553,
        None,
    ),
    "unsloth/Qwen4-35B-A3B-GGUF": (
        parts("Q8_0/Qwen4-35B-A3B-Q8_0-{}.gguf", 2)
        + parts("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-{}.gguf", 2)
        + ["MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf", "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", "mmproj-F16.gguf"],
        98515094067,
        None,
    ),
    "unsloth/gemma-3-4b-it-GGUF": (
        ["gemma-3-4b-it-Q4_K_M.gguf", "gemma-3-4b-it-Q8_0.gguf", "mmproj-F16.gguf"],
        7471578733,
        None,
    ),
}


def recorded(repo: str, rules: SelectionRules = RULES) -> Selection:
    return select(classify(listings.files(repo)), rules)


def test_every_recording_is_covered() -> None:
    assert sorted(EXPECTED) == listings.REPOS


@pytest.mark.parametrize("repo", sorted(EXPECTED))
def test_defaults_on_recorded_listing(repo: str) -> None:
    files = classify(listings.files(repo))
    chosen = select(files, RULES)
    models, total, problem = EXPECTED[repo]
    got = [f.file.path for f in files if f.category in MODEL_FILES and f.file.path in chosen.selected]
    assert sorted(got) == sorted(models)
    assert sum(f.file.size for f in files if f.file.path in chosen.selected) == total
    assert (chosen.problem.code if chosen.problem else None) == problem
    assert not chosen.blocked
    categories = {f.category for f in files if f.file.path in chosen.selected}
    assert not categories & {Category.IMATRIX, Category.OTHER}


def test_small_files_of_unticked_copies_stay_unticked() -> None:
    forge = recorded("joshuaswarren/SelfForge-35B").selected
    assert "README.md" in forge and "tokenizer.json" in forge
    assert not any("MLX-4bit" in path for path in forge)
    oss = recorded("openai/gpt-oss-20b").selected
    assert "config.json" in oss and not any(p.startswith(("original/", "metal/")) for p in oss)
    llama = recorded("meta-llama/Llama-3.3-70B-Instruct").selected
    assert "LICENSE" in llama and not any(p.startswith("original/") for p in llama)


def test_wanted_is_cut_to_what_was_chosen() -> None:
    assert recorded("unsloth/gemma-3-4b-it-GGUF").wanted == (("Q4_K_M",), ("Q8_0",))
    assert recorded("ggml-org/gpt-oss-20b-GGUF").wanted == RULES.wanted
    assert recorded("joshuaswarren/SelfForge-35B").wanted == RULES.wanted


def test_a_draft_comes_with_its_model_not_alone() -> None:
    repo = "ggml-org/gpt-oss-20b-GGUF"
    draft = "eagle3-gpt-oss-20b-Q8_0.gguf"
    weights = next(f.path for f in listings.files(repo) if f.path.lower().endswith("mxfp4.gguf"))
    assert draft in recorded(repo, replace(RULES, wanted=(("MXFP4",),))).selected
    by_hand = recorded(repo, replace(RULES, overrides={weights: True}))
    assert {draft, weights} <= by_hand.selected and by_hand.problem is None


def test_companions_are_known_before_a_model_file_is_chosen() -> None:
    repo = "unsloth/gemma-3-4b-it-GGUF"
    nothing = recorded(repo, replace(RULES, wanted=(("Q1_NONE",),), mmproj=("F16",)))
    assert nothing.companions == {"mmproj-F16.gguf"} and not nothing.companions & nothing.selected
    blocked = recorded(repo, replace(RULES, mmproj=("F16",), blocked=("mmproj*",)))
    assert blocked.companions == frozenset()


def test_problem_texts_say_what_there_is() -> None:
    problem = recorded("ggml-org/gpt-oss-20b-GGUF").problem
    assert problem and "UD-Q4_K_M or Q4_K_M or Q8_0" in problem.text and "Available: MXFP4" in problem.text
    problem = recorded("joshuaswarren/SelfForge-35B").problem
    assert problem and "SelfForge-35B-Gen6" in problem.text and "Choose which" in problem.text


def files_of(*paths: str, size: int = 1000) -> list[ClassifiedFile]:
    return classify([RemoteFile(p, size, FileHash(HashAlgo.SHA256, "0" * 64)) for p in paths])


def test_an_incomplete_set_is_reported() -> None:
    chosen = select(files_of("m-Q4_K_S-00001-of-00002.gguf"), replace(RULES, wanted=(("q4_k_s",),)))
    assert chosen.selected == {"m-Q4_K_S-00001-of-00002.gguf"}
    assert chosen.problem and chosen.problem.code == "parts_missing_upstream"
    assert "Q4_K_S" in chosen.problem.text and "part 2 of 2" in chosen.problem.text


QWEN = "unsloth/Qwen4-35B-A3B-GGUF"
DEEPSEEK = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"
ISTA = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"


def tables(repo: str, quants: str, **changes: Any) -> list[str]:
    """Quants of the separate tables that are selected along with these model quants."""
    rules = replace(RULES, wanted=tuple((q,) for q in quants.split()), **changes)
    chosen = recorded(repo, rules).selected
    return [
        f.quant or "" for f in classify(listings.files(repo))
        if f.category is Category.ENGRAM and f.file.path in chosen
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("repo", "quants", "preference", "expected"),
    [
        (QWEN, "UD-Q4_K_XL", "Q8_0 BF16", ["Q8_0"]),
        (QWEN, "UD-Q4_K_XL", "BF16 Q8_0", ["BF16"]),
        (QWEN, "UD-Q4_K_XL", "Q6_K BF16", ["BF16"]),
        # The same table, or a better one, is inside a quant that is kept.
        (QWEN, "UD-Q4_K_XL", "IQ4_NL", []),
        (QWEN, "UD-Q6_K_XL", "Q8_0", []),
        (QWEN, "BF16", "Q8_0", []),
        (QWEN, "UD-Q4_K_XL UD-Q6_K", "Q8_0", []),
        (QWEN, "UD-Q6_K_XL", "BF16", ["BF16"]),
        (DEEPSEEK, "UD-Q4_K_XL", "Q8_0 BF16", []),
        (DEEPSEEK, "UD-IQ1_S", "Q8_0 BF16", ["Q8_0"]),
        (DEEPSEEK, "UD-Q4_K_XL", "BF16", ["BF16"]),
        # MXFP8 is a little smaller than Q8_0, and llama.cpp cannot load it.
        (DEEPSEEK, "UD-Q8_K_XL", "Q8_0", ["Q8_0"]),
        # No match means none, as does an empty list.
        (QWEN, "UD-Q4_K_XL", "Q6_K", []),
        (QWEN, "UD-Q4_K_XL", "", []),
        # Without a model file there is no use for a table.
        (QWEN, "Q1_NONE", "Q8_0", []),
        # These quants have no table of their own, so they always get one.
        (ISTA, "Q4_K_S", "Q8_0 BF16", ["Q8_0"]),
        (ISTA, "Q4_K_S", "", ["BF16"]),
        (ISTA, "Q4_K_S", "Q6_K", ["BF16"]),
    ],
)
def test_which_engram_table_is_added(repo: str, quants: str, preference: str, expected: list[str]) -> None:
    assert tables(repo, quants, engram=tuple(preference.split())) == expected


def test_a_model_with_its_table_apart_is_complete() -> None:
    chosen = recorded(ISTA, replace(RULES, wanted=(("Q4_K_S",),)))
    assert chosen.problem is None


def test_choices_and_blocks_beat_the_engram_preference() -> None:
    table = "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
    bundled = "UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf"
    assert tables(QWEN, "UD-Q4_K_XL", blocked=("engram/*",)) == []
    assert tables(QWEN, "UD-Q4_K_XL", overrides={table: False}) == []
    assert tables(QWEN, "UD-Q6_K", overrides={table: True}) == ["Q8_0"]
    # A quant whose own table is blocked or unticked needs the separate one.
    assert tables(QWEN, "UD-Q6_K", blocked=(bundled,)) == ["Q8_0"]
    assert tables(QWEN, "UD-Q6_K", overrides={bundled: False}) == ["Q8_0"]


def test_the_engram_companion_and_what_replaces_it() -> None:
    chosen = recorded(QWEN)
    assert "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file" in chosen.companions
    assert {path.split("/")[0] for path in chosen.has_engram} == {
        "BF16", "Q8_0", "UD-Q6_K", "UD-Q6_K_XL", "UD-Q8_K_XL",
    }  # fmt: skip


def test_block_list_beats_choices_which_beat_rules() -> None:
    files = files_of("m-Q4_K_M.gguf", "m-Q8_0.gguf", "m-F16.gguf", "old/m-Q2_K.gguf", "README.md")
    rules = replace(
        RULES,
        overrides={"m-F16.gguf": True, "README.md": False, "old/m-Q2_K.gguf": True},
        blocked=("old/*", "m-Q8_0.gguf"),
    )
    chosen = select(files, rules)
    assert chosen.selected == {"m-Q4_K_M.gguf", "m-F16.gguf"}
    assert chosen.blocked == {"old/m-Q2_K.gguf", "m-Q8_0.gguf"}


@pytest.mark.parametrize(
    ("pattern", "matches"),
    [
        ("*.gguf", {"a/b/m.gguf", "M.gguf", "x[1].gguf"}),
        ("a*.gguf", {"a/b/m.gguf"}),
        ("?.gguf", {"M.gguf"}),
        ("m.gguf", set[str]()),
        ("M.gguf", {"M.gguf"}),
        ("x[1].gguf", {"x[1].gguf"}),
    ],
)
def test_block_patterns(pattern: str, matches: set[str]) -> None:
    files = files_of("a/b/m.gguf", "M.gguf", "x[1].gguf")
    assert select(files, replace(RULES, blocked=(pattern,))).blocked == matches


def test_choices_by_hand_end_the_complaints_about_quants() -> None:
    files = files_of("m-F16.gguf")
    assert select(files, RULES).problem
    assert select(files, replace(RULES, overrides={"m-F16.gguf": True})).problem is None
    # Unticking something is not a choice of what to keep.
    assert select(files, replace(RULES, overrides={"m-F16.gguf": False})).problem


def test_some_matching_slots_are_enough() -> None:
    chosen = select(files_of("m-Q8_0.gguf"), RULES)
    assert chosen.selected == {"m-Q8_0.gguf"} and chosen.problem is None
    assert chosen.wanted == (("UD-Q4_K_M", "Q4_K_M"), ("Q8_0",))


def test_no_wanted_quants_or_no_labels_need_the_user() -> None:
    empty = select(files_of("m-Q8_0.gguf"), replace(RULES, wanted=()))
    assert empty.problem and empty.problem.code == "no_quant_match" and "Q8_0" in empty.problem.text
    plain = select(files_of("model.gguf"), RULES)
    assert plain.problem and "no quant label" in plain.problem.text and not plain.selected


def test_largest_projector_when_none_is_preferred() -> None:
    sizes = {"mmproj-Q4_0.gguf": 10, "mmproj-F32.gguf": 30, "m-Q8_0.gguf": 5}
    files = classify(
        [RemoteFile(p, s, FileHash(HashAlgo.SHA256, "0" * 64)) for p, s in sizes.items()]
    )
    assert select(files, RULES).selected == {"mmproj-F32.gguf", "m-Q8_0.gguf"}


def test_adapters_follow_the_setting_only_inside_a_model_repo() -> None:
    off = replace(RULES, include_loras=False)
    assert select(files_of("m-Q8_0.gguf", "x-lora.gguf"), off).selected == {"m-Q8_0.gguf"}
    alone = select(files_of("adapter_config.json", "adapter_model.safetensors"), off)
    assert len(alone.selected) == 2 and alone.problem is None


def test_bin_beside_safetensors_is_a_copy_but_not_on_its_own() -> None:
    both = files_of("model.safetensors", "pytorch_model.bin", "consolidated.safetensors", "config.json")
    assert select(both, RULES).selected == {"model.safetensors", "config.json"}
    assert select(files_of("pytorch_model.bin"), RULES).selected == {"pytorch_model.bin"}
    only = "original/consolidated.00.pth"
    assert select(files_of(only), RULES).selected == {only}


def test_ticking_a_copy_brings_its_config() -> None:
    files = files_of("model.safetensors", "original/model.safetensors", "original/config.json")
    assert "original/config.json" not in select(files, RULES).selected
    rules = replace(RULES, overrides={"original/model.safetensors": True})
    assert "original/config.json" in select(files, rules).selected


def test_nothing_recognised_selects_nothing_and_does_not_complain() -> None:
    chosen = select(files_of("model.onnx"), RULES)
    assert not chosen.selected and chosen.problem is None


@pytest.mark.parametrize(
    ("pattern", "path", "hit"),
    [
        ("*.gguf", "a/b.gguf", True),
        ("*.gguf", "a/b.gguf2", False),
        ("a*b*c", "a-b-b-c", True),
        ("a*b*c", "a-c-b", False),
        ("*ab*ab", "ab-ab-ab", True),
        ("*ab*ab", "ab", False),
        ("a**c", "ac", True),
        ("Old?/*", "Old1/x\ny", True),
        ("*", "", True),
        ("x.y", "xzy", False),
        ("*a" * 30 + "*b", "a" * 200, False),
    ],
)
def test_block_patterns(pattern: str, path: str, hit: bool) -> None:
    started = time.process_time()
    matcher = _matcher([pattern])
    assert matcher is not None
    assert bool(matcher.fullmatch(path)) is hit
    assert time.process_time() - started < 1


def test_a_long_list_of_missing_parts_is_cut_short() -> None:
    hash_ = FileHash(HashAlgo.SHA256, "0" * 64)
    files = classify([RemoteFile("m-Q4_K_M-00001-of-00500.gguf", 1000, hash_)])
    problem = select(files, RULES).problem
    assert problem is not None
    assert "part 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 and more of 500 is not there" in problem.text
