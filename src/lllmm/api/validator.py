"""Checks requests against contracts/openapi.json.

Supports a fixed set of schema keywords. Any other keyword makes the app refuse to start, so a
contract can never ask for a check that silently does not happen.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

Schema = dict[str, Any]

CHECKED = frozenset(
    {
        "$ref", "anyOf", "type", "enum",
        "properties", "required", "additionalProperties",
        "items", "minItems", "maxItems",
        "minLength", "maxLength", "pattern",
        "minimum", "maximum",
    }
)  # fmt: skip
ANNOTATIONS = frozenset({"description", "default", "format", "x-transitions"})
TYPES = frozenset({"object", "array", "string", "integer", "boolean", "null"})
METHODS = ("get", "post", "put", "patch", "delete")


class ContractError(Exception):
    """The contract itself is unusable."""


@dataclass(frozen=True, slots=True)
class Issue:
    location: str
    message: str


@dataclass(frozen=True, slots=True)
class Parameter:
    name: str
    location: str
    required: bool
    schema: Schema


@dataclass(frozen=True, slots=True)
class Operation:
    operation_id: str
    method: str
    path: str
    parameters: tuple[Parameter, ...]
    body: Schema | None
    public: bool
    """Works without logging in."""
    success: int


def contract_path() -> Path:
    """Inside the installed package, or at the top of a source checkout."""
    packaged = Path(__file__).parent.parent / "openapi.json"
    return packaged if packaged.exists() else Path(__file__).parents[3] / "contracts/openapi.json"


class Contract:
    def __init__(self, document: Mapping[str, Any]) -> None:
        self.document = document
        self._schemas: dict[str, Schema] = document["components"]["schemas"]
        for name, schema in self._schemas.items():
            self.check_schema(schema, f"#/components/schemas/{name}")
        self.operations: dict[str, Operation] = {}
        for path, item in document["paths"].items():
            for method in METHODS:
                if method in item:
                    operation = self._operation(method, path, item[method])
                    self.operations[operation.operation_id] = operation

    @classmethod
    def load(cls, path: Path | None = None) -> Contract:
        return cls(json.loads((path or contract_path()).read_text(encoding="utf-8")))

    def schema(self, name: str) -> Schema:
        return self._schemas[name]

    def inline(self, schema: Schema) -> Schema:
        """A copy that stands on its own: no references, and no keywords of our own."""
        if "$ref" in schema:
            own = {k: v for k, v in schema.items() if k != "$ref"}
            return {**self.inline(self._schemas[self._ref_name(schema["$ref"])]), **own}
        copy = {k: v for k, v in schema.items() if not k.startswith("x-")}
        if "properties" in schema:
            copy["properties"] = {k: self.inline(v) for k, v in schema["properties"].items()}
        if "items" in schema:
            copy["items"] = self.inline(schema["items"])
        if "anyOf" in schema:
            copy["anyOf"] = [self.inline(option) for option in schema["anyOf"]]
        return copy

    def _operation(self, method: str, path: str, raw: dict[str, Any]) -> Operation:
        where = f"{method.upper()} {path}"
        parameters: list[Parameter] = []
        for p in raw.get("parameters", ()):
            self.check_schema(p["schema"], f"{where} {p['name']}")
            parameters.append(Parameter(p["name"], p["in"], p.get("required", False), p["schema"]))
        body: Schema | None = None
        if "requestBody" in raw:
            body = raw["requestBody"]["content"]["application/json"]["schema"]
            assert body is not None
            self.check_schema(body, f"{where} body")
        success = next(int(code) for code in raw["responses"] if code != "default")
        return Operation(
            raw["operationId"], method, path, tuple(parameters), body, raw.get("security") == [], success
        )

    def check_schema(self, schema: Schema, where: str) -> None:
        unknown = schema.keys() - CHECKED - ANNOTATIONS
        if unknown:
            raise ContractError(f"{where}: unsupported keywords {sorted(unknown)}")
        if "$ref" in schema:
            name = self._ref_name(schema["$ref"])
            if name not in self._schemas:
                raise ContractError(f"{where}: unknown reference {schema['$ref']}")
            if schema.keys() & (CHECKED - {"$ref"}):
                raise ContractError(f"{where}: $ref cannot be combined with other checks")
            return
        for option in schema.get("anyOf", ()):
            self.check_schema(option, f"{where} anyOf")
        for declared in self._types(schema):
            if declared not in TYPES:
                raise ContractError(f"{where}: unsupported type {declared}")
        extra = schema.get("additionalProperties", True)
        if not isinstance(extra, bool):
            raise ContractError(f"{where}: additionalProperties must be true or false")
        for name, child in schema.get("properties", {}).items():
            self.check_schema(child, f"{where}.{name}")
        if "items" in schema:
            self.check_schema(schema["items"], f"{where}[]")
        if "pattern" in schema:
            re.compile(schema["pattern"])

    @staticmethod
    def _ref_name(ref: str) -> str:
        return ref.removeprefix("#/components/schemas/")

    @staticmethod
    def _types(schema: Schema) -> list[str]:
        declared = schema.get("type", [])
        return [declared] if isinstance(declared, str) else list(declared)

    def validate(self, schema: Schema, value: Any, location: str) -> list[Issue]:
        """Every problem with value. An empty list means it is valid."""
        return list(self._issues(schema, value, location))

    def _issues(self, schema: Schema, value: Any, at: str) -> Iterable[Issue]:
        if "$ref" in schema:
            yield from self._issues(self._schemas[self._ref_name(schema["$ref"])], value, at)
            return
        if "anyOf" in schema:
            results = [self.validate(option, value, at) for option in schema["anyOf"]]
            if all(results):
                # The option that got furthest gives the most useful message.
                yield from min(results, key=len)
        types = self._types(schema)
        if types and not any(_is_type(value, t) for t in types):
            yield Issue(at, f"must be {' or '.join(types)}")
            return
        if "enum" in schema and not any(_same(value, allowed) for allowed in schema["enum"]):
            yield Issue(at, "must be one of: " + ", ".join(str(e) for e in schema["enum"]))
        if isinstance(value, str):
            yield from _string_issues(schema, value, at)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in schema and value < schema["minimum"]:
                yield Issue(at, f"must be at least {schema['minimum']}")
            if "maximum" in schema and value > schema["maximum"]:
                yield Issue(at, f"must be at most {schema['maximum']}")
        elif isinstance(value, list):
            yield from self._array_issues(schema, cast(list[Any], value), at)
        elif isinstance(value, dict):
            yield from self._object_issues(schema, cast(dict[str, Any], value), at)

    def _array_issues(self, schema: Schema, value: list[Any], at: str) -> Iterable[Issue]:
        if len(value) < schema.get("minItems", 0):
            yield Issue(at, f"needs at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            yield Issue(at, f"takes at most {schema['maxItems']} items")
            return
        if "items" in schema:
            for index, item in enumerate(value):
                yield from self._issues(schema["items"], item, f"{at}[{index}]")

    def _object_issues(self, schema: Schema, value: dict[str, Any], at: str) -> Iterable[Issue]:
        properties: dict[str, Schema] = schema.get("properties", {})
        for name in schema.get("required", ()):
            if name not in value:
                yield Issue(f"{at}.{name}", "is required")
        for name, child in value.items():
            if name in properties:
                yield from self._issues(properties[name], child, f"{at}.{name}")
            elif schema.get("additionalProperties") is False:
                yield Issue(f"{at}.{name}", "is not a known field")

    def parse_parameters(
        self, operation: Operation, location: str, raw: Mapping[str, list[str]]
    ) -> tuple[dict[str, Any], list[Issue]]:
        """Convert text parameters to their declared types, apply defaults and check them."""
        values: dict[str, Any] = {}
        issues: list[Issue] = []
        known = [p for p in operation.parameters if p.location == location]
        for name in raw.keys() - {p.name for p in known}:
            issues.append(Issue(f"{location}.{name}", "is not a known parameter"))
        for p in known:
            at = f"{location}.{p.name}"
            given = raw.get(p.name, [])
            if len(given) > 1:
                issues.append(Issue(at, "was given more than once"))
            elif given:
                value = self._from_text(p.schema, given[0])
                found = self.validate(p.schema, value, at)
                issues.extend(found)
                if not found:
                    values[p.name] = value
            elif p.required:
                issues.append(Issue(at, "is required"))
            elif "default" in p.schema:
                values[p.name] = p.schema["default"]
        return values, issues

    def _from_text(self, schema: Schema, text: str) -> Any:
        if "$ref" in schema:
            return self._from_text(self._schemas[self._ref_name(schema["$ref"])], text)
        types = self._types(schema)
        # Limited length: int() refuses huge numbers with an exception.
        if "integer" in types and re.fullmatch(r"-?[0-9]{1,18}", text):
            return int(text)
        if "boolean" in types and text in ("true", "false"):
            return text == "true"
        return text


def _string_issues(schema: Schema, value: str, at: str) -> Iterable[Issue]:
    if len(value) < schema.get("minLength", 0):
        yield Issue(at, "must not be empty" if schema["minLength"] == 1 else "is too short")
    if "maxLength" in schema and len(value) > schema["maxLength"]:
        yield Issue(at, f"must be at most {schema['maxLength']} characters")
    if "pattern" in schema and not _search(schema["pattern"], value):
        yield Issue(at, "has the wrong format")


def _search(pattern: str, value: str) -> bool:
    # In JSON Schema, $ matches only at the very end. Python's also matches before a newline.
    return re.search(re.sub(r"(?<!\\)\$$", r"\\Z", pattern), value) is not None


def _is_type(value: Any, name: str) -> bool:
    match name:
        case "null":
            return value is None
        case "boolean":
            return isinstance(value, bool)
        case "integer":
            if isinstance(value, bool):
                return False
            return isinstance(value, int) or (isinstance(value, float) and value.is_integer())
        case "string":
            return isinstance(value, str)
        case "array":
            return isinstance(value, list)
        case _:
            return isinstance(value, dict)


def _same(left: Any, right: Any) -> bool:
    """Equal as JSON: unlike in Python, true is not 1."""
    return isinstance(left, bool) == isinstance(right, bool) and left == right
