"""Strict JSON schema transformation for tool definitions.

When model providers require `strict: true` on tool definitions, they also require
`"additionalProperties": false` on every `object` type in the input schema. This module
provides a utility to recursively apply that constraint.

Modeled after OpenAI's `_ensure_strict_json_schema`:
https://github.com/openai/openai-python/blob/main/src/openai/lib/_pydantic.py
"""

import copy
import logging
from typing import Any

logger = logging.getLogger(__name__)

# Keywords that describe a property rather than constrain its value, kept on the outer node when it is made nullable.
_ANNOTATION_KEYS = frozenset({"title", "description", "default"})

# Types that take OpenAI's ``[type, "null"]`` nullable form. Object and array nodes are wrapped in ``anyOf`` so they
# keep ``"type": "object"`` and still get ``"additionalProperties": false``.
_SCALAR_TYPES = frozenset({"string", "integer", "number", "boolean"})


def ensure_strict_json_schema(
    schema: dict[str, Any],
    *,
    require_all_properties: bool = False,
) -> dict[str, Any]:
    """Ensure a JSON schema conforms to strict tool use requirements.

    Creates a deep copy of the schema and recursively:
    1. Adds ``"additionalProperties": false`` to all ``object`` types that do not already define it
    2. Optionally adds all properties to the ``required`` array (needed for OpenAI), making each property that was
       optional nullable so the model can still leave it unset
    3. Handles ``$defs``, ``definitions``, ``anyOf``, ``allOf``, ``items``, and ``$ref``

    Args:
        schema: The JSON schema to process. A deep copy is made internally so the original is not mutated.
        require_all_properties: If True, set ``required`` to include all property keys and make each property that
            was optional accept ``null``. OpenAI strict mode requires this, including OpenAI models on Bedrock;
            Anthropic models do not. Pass the model's tool input through ``drop_null_optional_arguments`` to turn
            those nulls back into omitted arguments.

    Returns:
        A new schema dict with strict-mode constraints applied.
    """
    schema_copy = copy.deepcopy(schema)
    _apply_strict(schema_copy, root=schema_copy, require_all_properties=require_all_properties)
    return schema_copy


def _apply_strict(
    schema: dict[str, Any],
    *,
    root: dict[str, Any],
    require_all_properties: bool,
) -> None:
    """Recursively apply strict-mode constraints to a JSON schema in place.

    Args:
        schema: The schema node to process (modified in place).
        root: The root schema, used for resolving ``$ref`` pointers.
        require_all_properties: If True, add all properties to ``required``.
    """
    # Process $defs / definitions blocks
    for defs_key in ("$defs", "definitions"):
        defs = schema.get(defs_key)
        if isinstance(defs, dict):
            for def_schema in defs.values():
                if isinstance(def_schema, dict):
                    _apply_strict(def_schema, root=root, require_all_properties=require_all_properties)

    # Add additionalProperties: false to object types that lack it
    if schema.get("type") == "object" and "additionalProperties" not in schema:
        schema["additionalProperties"] = False

    # Process properties and optionally enforce required
    properties = schema.get("properties")
    if isinstance(properties, dict):
        if require_all_properties:
            _require_all_properties(schema, properties)

        for prop_schema in properties.values():
            if isinstance(prop_schema, dict):
                _apply_strict(prop_schema, root=root, require_all_properties=require_all_properties)

    # Process array items
    items = schema.get("items")
    if isinstance(items, dict):
        _apply_strict(items, root=root, require_all_properties=require_all_properties)

    # Process anyOf variants
    any_of = schema.get("anyOf")
    if isinstance(any_of, list):
        for variant in any_of:
            if isinstance(variant, dict):
                _apply_strict(variant, root=root, require_all_properties=require_all_properties)

    # Process allOf variants
    all_of = schema.get("allOf")
    if isinstance(all_of, list):
        for entry in all_of:
            if isinstance(entry, dict):
                _apply_strict(entry, root=root, require_all_properties=require_all_properties)

    # Process oneOf variants
    one_of = schema.get("oneOf")
    if isinstance(one_of, list):
        for variant in one_of:
            if isinstance(variant, dict):
                _apply_strict(variant, root=root, require_all_properties=require_all_properties)

    # Resolve $ref combined with other keys by inlining the referenced schema
    ref = schema.get("$ref")
    if isinstance(ref, str) and len(schema) > 1:
        resolved = _resolve_ref(root, ref)
        if isinstance(resolved, dict):
            # Inline the resolved schema, giving priority to existing keys
            merged = {**copy.deepcopy(resolved), **schema}
            merged.pop("$ref", None)
            schema.clear()
            schema.update(merged)
            # Re-apply strict to the inlined schema
            _apply_strict(schema, root=root, require_all_properties=require_all_properties)


def _require_all_properties(schema: dict[str, Any], properties: dict[str, Any]) -> None:
    """List every property as required, making each one that was optional nullable."""
    required = set(schema.get("required", []))
    for name, prop_schema in properties.items():
        if name not in required and isinstance(prop_schema, dict):
            properties[name] = _make_nullable(prop_schema)
    schema["required"] = list(properties.keys())


def _make_nullable(schema: dict[str, Any]) -> dict[str, Any]:
    """Make a property schema also accept ``null``, keeping its annotations on the outer node.

    A scalar ``type`` takes OpenAI's ``[type, "null"]`` form; anything else is wrapped in ``anyOf``.
    """
    if _accepts_null(schema):
        return schema
    schema_type = schema.get("type")
    if "enum" not in schema and "const" not in schema:
        if isinstance(schema_type, str) and schema_type in _SCALAR_TYPES:
            return {**schema, "type": [schema_type, "null"]}
        if isinstance(schema_type, list):
            return {**schema, "type": [*schema_type, "null"]}
    inner = {key: value for key, value in schema.items() if key not in _ANNOTATION_KEYS}
    annotations = {key: value for key, value in schema.items() if key in _ANNOTATION_KEYS}
    return {"anyOf": [inner, {"type": "null"}], **annotations}


def _accepts_null(schema: dict[str, Any]) -> bool:
    """Whether a schema node explicitly allows ``null`` through its type, enum, const or a union variant."""
    schema_type = schema.get("type")
    if schema_type == "null" or (isinstance(schema_type, list) and "null" in schema_type):
        return True
    enum = schema.get("enum")
    if (isinstance(enum, list) and None in enum) or ("const" in schema and schema["const"] is None):
        return True
    return any(_accepts_null(variant) for variant in _variants(schema))


def _variants(schema: dict[str, Any]) -> list[dict[str, Any]]:
    """The ``anyOf`` and ``oneOf`` alternatives of a schema node."""
    return [
        variant
        for key in ("anyOf", "oneOf")
        if isinstance(schema.get(key), list)
        for variant in schema[key]
        if isinstance(variant, dict)
    ]


def has_optional_property(schema: Any) -> bool:
    """Whether any object in the schema has a property that is not required and does not accept ``null``.

    These are the properties ``require_all_properties`` makes nullable.
    """
    if isinstance(schema, list):
        return any(has_optional_property(item) for item in schema)
    if not isinstance(schema, dict):
        return False
    properties = schema.get("properties")
    if isinstance(properties, dict):
        required = set(schema.get("required", []))
        if any(
            name not in required and isinstance(prop, dict) and not _accepts_null(prop)
            for name, prop in properties.items()
        ):
            return True
    return any(has_optional_property(value) for value in schema.values())


def drop_null_optional_arguments(value: Any, schema: dict[str, Any]) -> Any:
    """Remove ``null`` values that a model sent for optional properties made nullable by ``require_all_properties``.

    A property is dropped only when it is absent from the original schema's ``required`` list and the original
    property schema does not itself accept ``null``, so the tool sees the argument as omitted and applies its default.
    Where the schema does not say unambiguously which object shape a value has, the value is left as it is.

    Args:
        value: The tool input the model produced.
        schema: The original (untransformed) tool input schema.

    Returns:
        A copy of ``value`` without those nulls.
    """
    return _drop_nulls(value, schema, root=schema)


def _drop_nulls(value: Any, schema: dict[str, Any], *, root: dict[str, Any]) -> Any:
    """Drop unset optional nulls from ``value`` and, recursively, from the objects and arrays inside it."""
    if isinstance(value, list):
        items = _items_schema(schema, root, frozenset())
        return [_drop_nulls(item, items, root=root) for item in value] if items is not None else value
    if not isinstance(value, dict):
        return value

    shape = _object_shape(value, schema, root, frozenset())
    if shape is None:
        return value
    properties, required = shape
    return {
        key: _drop_nulls(item, properties[key], root=root) if key in properties else item
        for key, item in value.items()
        if not (item is None and key in properties and key not in required and not _accepts_null(properties[key]))
    }


def _deref(schema: dict[str, Any], root: dict[str, Any], seen: frozenset[str]) -> tuple[dict[str, Any], frozenset[str]]:
    """Follow a chain of ``$ref`` pointers, stopping at a ref already followed on this path."""
    while isinstance(schema.get("$ref"), str) and schema["$ref"] not in seen:
        ref = schema["$ref"]
        seen = seen | {ref}
        target = dict(_resolve_ref(root, ref) or {})
        if "properties" in schema:
            target.pop("required", None)
        schema = {**target, **{key: item for key, item in schema.items() if key != "$ref"}}
    return schema, seen


def _object_shape(
    value: dict[str, Any], schema: dict[str, Any], root: dict[str, Any], seen: frozenset[str]
) -> tuple[dict[str, dict[str, Any]], set[str]] | None:
    """The properties and required names describing ``value``, merging ``allOf`` entries and picking a union variant.

    Returns None when no shape, or more than one union variant, fits the value's keys.
    """
    node, seen = _deref(schema, root, seen)
    properties = {key: item for key, item in (node.get("properties") or {}).items() if isinstance(item, dict)}
    required = set(node.get("required", []))
    for entry in node.get("allOf") or []:
        entry_shape = _object_shape(value, entry, root, seen) if isinstance(entry, dict) else None
        if entry_shape is not None:
            properties.update(entry_shape[0])
            required.update(entry_shape[1])
    if properties:
        return properties, required

    fitting = [
        shape
        for variant in _variants(node)
        if (shape := _object_shape(value, variant, root, seen)) is not None and value.keys() <= shape[0].keys()
    ]
    return fitting[0] if len(fitting) == 1 else None


def _items_schema(schema: dict[str, Any], root: dict[str, Any], seen: frozenset[str]) -> dict[str, Any] | None:
    """The ``items`` schema describing an array value, from the node itself or its only array variant."""
    node, seen = _deref(schema, root, seen)
    items = node.get("items")
    if isinstance(items, dict):
        return items
    fitting = [found for variant in _variants(node) if (found := _items_schema(variant, root, seen)) is not None]
    return fitting[0] if len(fitting) == 1 else None


def _resolve_ref(root: dict[str, Any], ref: str) -> dict[str, Any] | None:
    """Resolve a JSON Schema ``$ref`` pointer against the root schema.

    Args:
        root: The root schema containing definitions.
        ref: A JSON pointer string (e.g., ``#/$defs/MyModel``).

    Returns:
        The resolved schema dict, or None if resolution fails.
    """
    if not ref.startswith("#/"):
        logger.warning("ref=<%s> | unexpected $ref format, skipping resolution", ref)
        return None

    path = ref[2:].split("/")
    current: Any = root
    for key in path:
        if not isinstance(current, dict) or key not in current:
            logger.warning("ref=<%s> | failed to resolve $ref path", ref)
            return None
        current = current[key]

    if not isinstance(current, dict):
        logger.warning("ref=<%s> | resolved to non-dict value", ref)
        return None

    return current
