"""The contract, the code's types and the request validator must agree."""

from __future__ import annotations

import typing
from enum import StrEnum
from typing import Any

import jsonschema
import pytest

from lllmm import domain, dto
from lllmm.api.validator import Contract, ContractError

CONTRACT = Contract.load()
SCHEMAS: dict[str, Any] = CONTRACT.document["components"]["schemas"]
VALIDATORS = {
    name: jsonschema.Draft202012Validator(
        {"$ref": f"#/components/schemas/{name}", "components": {"schemas": SCHEMAS}}
    )
    for name in SCHEMAS
}


def test_every_object_schema_has_the_same_fields_as_its_type() -> None:
    for name, schema in SCHEMAS.items():
        if "properties" not in schema:
            continue
        shape = getattr(dto, name)
        assert set(shape.__annotations__) == set(schema["properties"]), name
        # Annotations are text here, so __required_keys__ does not see NotRequired.
        optional = {
            field
            for field, hint in shape.__annotations__.items()
            if hint.__forward_arg__.startswith("NotRequired[")
        }
        assert optional == set(schema["properties"]) - set(schema["required"]), name


def test_every_enum_has_the_same_values_as_its_type() -> None:
    for name, schema in SCHEMAS.items():
        if "enum" in schema:
            assert schema["enum"] == [e.value for e in getattr(domain, name)], name


def test_unit_transitions_match() -> None:
    declared = SCHEMAS["UnitStatus"]["x-transitions"]
    assert declared == {k: sorted(v) for k, v in domain.UNIT_TRANSITIONS.items()}
    assert set(domain.UNIT_TRANSITIONS) == set(domain.UnitStatus)


def test_errors_document_themselves() -> None:
    def every(cls: type[domain.LllmmError]) -> typing.Iterator[type[domain.LllmmError]]:
        yield cls
        for sub in cls.__subclasses__():
            yield from every(sub)

    for cls in every(domain.LllmmError):
        assert cls.code.islower() and 400 <= cls.http_status < 600


def test_operations() -> None:
    public = {name for name, op in CONTRACT.operations.items() if op.public}
    assert public == {"getStatus", "login", "logout"}
    for op in CONTRACT.operations.values():
        in_path = {p.name for p in op.parameters if p.location == "path"}
        assert all(f"{{{name}}}" in op.path for name in in_path)
        assert op.path.count("{") == len(in_path)


# Values that probe each keyword the validator supports, against every schema used in requests.
PROBES: list[Any] = [
    None, True, False, 0, 1, -1, 1.0, 1.5, 8, 9, 10**20, "", "a", "high", "High", "x" * 2000, [], {}, [1], ["a"],
    [[]], [["Q4_K_M"]], {"priority": "high"}, {"priority": "nope"}, {"priority": None}, {"priority": "low", "extra": 1},
    {"refs": []}, {"refs": ["a/b"]}, {"refs": [""]}, {"refs": [1]}, {"refs": ["a"] * 101}, {"refs": "a/b"},
    {"parallel_downloads": 0}, {"parallel_downloads": 8}, {"parallel_downloads": 9}, {"parallel_downloads": True},
    {"parallel_downloads": 2.0}, {"parallel_downloads": "2"}, {"quota_bytes": None}, {"quota_bytes": -1},
    {"setup_complete": True}, {"setup_complete": False}, {"setup_complete": 1}, {"hf_token": None}, {"hf_token": ""},
    {"default_quants": [["Q4_K_M", "Q8_0"]]}, {"default_quants": [[]]}, {"default_quants": [["has space"]]},
    {"schedule_high": {"every": "day", "weekday": 0, "time": "03:00"}},
    {"schedule_high": {"every": "month", "weekday": 7, "time": "24:00"}}, {"schedule_high": {"every": "day"}},
    {"pattern": "*"}, {"pattern": ""},
    {"file_ids": [1, 2], "block": True}, {"file_ids": [0]}, {"file_ids": ["1"]}, {"quant": "Q4_K_M"},
    {"file_ids": [1], "action": "download"}, {"file_ids": [], "action": "download"}, {"file_ids": [1], "action": "x"},
    {"category": None}, {"category": "lora"}, {"category": "nope"}, {"category": 3}, {"action": "pause"},
    {"preview_id": 1, "items": [{"repo_id": "a/b"}]}, {"preview_id": 1, "items": []},
    {"preview_id": 1, "items": [{"repo_id": "a/b", "priority": "low", "selected": ["x"]}]},
    {"preview_id": 1, "items": [{"repo_id": "a/b", "other": 1}]}, {"password": "x"}, {"path": "a/b"},
    {"model_ids": [1]}, {"model_ids": []}, {"model_ids": None},
]  # fmt: skip


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_validator_agrees_with_jsonschema(name: str) -> None:
    for value in PROBES:
        ours = not CONTRACT.validate(SCHEMAS[name], value, "body")
        assert ours == VALIDATORS[name].is_valid(value), (name, value)


def test_patterns_end_where_the_text_ends() -> None:
    """The jsonschema package lets a final newline through. The standard does not, nor do we."""
    assert not CONTRACT.validate(SCHEMAS["QuantLabel"], "Q4_K_M", "body")
    assert CONTRACT.validate(SCHEMAS["QuantLabel"], "Q4_K_M\n", "body")


def test_says_where_the_problem_is() -> None:
    issues = CONTRACT.validate(
        SCHEMAS["SettingsPatch"], {"default_quants": [["ok"], ["no good"]], "nope": 1}, "body"
    )
    assert {(i.location, i.message) for i in issues} == {
        ("body.default_quants[1][0]", "has the wrong format"),
        ("body.nope", "is not a known field"),
    }


def test_query_parameters_are_converted_and_checked() -> None:
    op = CONTRACT.operations["listFiles"]
    values, issues = CONTRACT.parse_parameters(
        op, "query", {"page": ["2"], "selected": ["true"], "category": ["lora"]}
    )
    assert (values, issues) == ({"page": 2, "page_size": 50, "selected": True, "category": "lora"}, [])

    bad = {"page": ["0"], "page_size": ["x"], "selected": ["yes"], "nope": ["1"], "q": ["a", "b"], "status": ["?"]}
    values, issues = CONTRACT.parse_parameters(op, "query", bad)
    assert values == {}
    assert {i.location for i in issues} == {f"query.{name}" for name in bad}

    _, issues = CONTRACT.parse_parameters(op, "path", {})
    assert [(i.location, i.message) for i in issues] == [("path.model_id", "is required")]
    _, issues = CONTRACT.parse_parameters(op, "path", {"model_id": ["9" * 5000]})
    assert issues


@pytest.mark.parametrize(
    "schema",
    [
        {"oneOf": []},
        {"type": "number"},
        {"type": "object", "additionalProperties": {"type": "string"}},
        {"type": "array", "items": {"uniqueItems": True}},
        {"type": "object", "properties": {"a": {"multipleOf": 2}}},
        {"$ref": "#/components/schemas/Nope"},
        {"$ref": "#/components/schemas/A", "type": "string"},
        {"anyOf": [{"not": {}}]},
    ],
)
def test_refuses_a_contract_it_cannot_enforce(schema: dict[str, Any]) -> None:
    with pytest.raises(ContractError):
        Contract({"components": {"schemas": {"A": schema}}, "paths": {}})
