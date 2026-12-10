import pytest

from strands.models._strict_schema import drop_null_optional_arguments, ensure_strict_json_schema, has_optional_property


def test_basic_object():
    schema = {
        "type": "object",
        "properties": {"x": {"type": "string"}},
    }
    result = ensure_strict_json_schema(schema)

    assert result == {
        "type": "object",
        "properties": {"x": {"type": "string"}},
        "additionalProperties": False,
    }
    assert "additionalProperties" not in schema


def test_nested_objects():
    schema = {
        "type": "object",
        "properties": {
            "outer": {
                "type": "object",
                "properties": {"inner": {"type": "integer"}},
            }
        },
    }
    result = ensure_strict_json_schema(schema)

    assert result == {
        "type": "object",
        "properties": {
            "outer": {
                "type": "object",
                "properties": {"inner": {"type": "integer"}},
                "additionalProperties": False,
            }
        },
        "additionalProperties": False,
    }


def test_defs():
    schema = {
        "type": "object",
        "properties": {"item": {"$ref": "#/$defs/MyItem"}},
        "$defs": {
            "MyItem": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
            }
        },
    }
    result = ensure_strict_json_schema(schema)

    assert result["additionalProperties"] is False
    assert result["$defs"]["MyItem"] == {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "additionalProperties": False,
    }


def test_definitions():
    schema = {
        "type": "object",
        "properties": {"item": {"$ref": "#/definitions/MyItem"}},
        "definitions": {
            "MyItem": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
            }
        },
    }
    result = ensure_strict_json_schema(schema)

    assert result["additionalProperties"] is False
    assert result["definitions"]["MyItem"] == {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "additionalProperties": False,
    }


def test_ref_inline():
    schema = {
        "type": "object",
        "properties": {
            "item": {
                "$ref": "#/$defs/MyItem",
                "description": "An item",
            }
        },
        "$defs": {
            "MyItem": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
            }
        },
    }
    result = ensure_strict_json_schema(schema)

    assert result["properties"]["item"] == {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "description": "An item",
        "additionalProperties": False,
    }


def test_ref_inline_uses_deep_copy():
    """Two properties referencing the same $def get independent copies."""
    schema = {
        "type": "object",
        "properties": {
            "a": {"$ref": "#/$defs/Shared", "description": "first"},
            "b": {"$ref": "#/$defs/Shared", "description": "second"},
        },
        "$defs": {
            "Shared": {
                "type": "object",
                "properties": {"val": {"type": "string"}},
            }
        },
    }
    result = ensure_strict_json_schema(schema)

    assert result["properties"]["a"]["description"] == "first"
    assert result["properties"]["b"]["description"] == "second"
    assert result["properties"]["a"] is not result["properties"]["b"]


def test_arrays_anyof_allof():
    schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {"type": "object", "properties": {"a": {"type": "string"}}},
            },
            "union": {
                "anyOf": [
                    {"type": "object", "properties": {"b": {"type": "string"}}},
                    {"type": "null"},
                ]
            },
            "intersection": {
                "allOf": [
                    {"type": "object", "properties": {"c": {"type": "string"}}},
                ]
            },
        },
    }
    result = ensure_strict_json_schema(schema)

    assert result == {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"a": {"type": "string"}},
                    "additionalProperties": False,
                },
            },
            "union": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {"b": {"type": "string"}},
                        "additionalProperties": False,
                    },
                    {"type": "null"},
                ]
            },
            "intersection": {
                "allOf": [
                    {
                        "type": "object",
                        "properties": {"c": {"type": "string"}},
                        "additionalProperties": False,
                    },
                ]
            },
        },
        "additionalProperties": False,
    }


def test_oneof():
    schema = {
        "type": "object",
        "properties": {
            "value": {
                "oneOf": [
                    {"type": "object", "properties": {"a": {"type": "string"}}},
                    {"type": "object", "properties": {"b": {"type": "integer"}}},
                ]
            }
        },
    }
    result = ensure_strict_json_schema(schema)

    assert result == {
        "type": "object",
        "properties": {
            "value": {
                "oneOf": [
                    {"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": False},
                    {"type": "object", "properties": {"b": {"type": "integer"}}, "additionalProperties": False},
                ]
            }
        },
        "additionalProperties": False,
    }


def test_require_all_properties():
    schema = {
        "type": "object",
        "properties": {
            "required_field": {"type": "string"},
            "optional_field": {"type": "string"},
        },
        "required": ["required_field"],
    }

    without = ensure_strict_json_schema(schema)
    assert without["required"] == ["required_field"]

    with_all = ensure_strict_json_schema(schema, require_all_properties=True)
    assert set(with_all["required"]) == {"required_field", "optional_field"}


def test_preserves_additional_properties_true():
    schema = {
        "type": "object",
        "properties": {"x": {"type": "string"}},
        "additionalProperties": True,
    }
    result = ensure_strict_json_schema(schema)

    assert result == {
        "type": "object",
        "properties": {"x": {"type": "string"}},
        "additionalProperties": True,
    }


def test_preserves_additional_properties_false():
    schema = {
        "type": "object",
        "properties": {"x": {"type": "string"}},
        "additionalProperties": False,
    }
    result = ensure_strict_json_schema(schema)

    assert result == {
        "type": "object",
        "properties": {"x": {"type": "string"}},
        "additionalProperties": False,
    }


def test_non_object_type_unchanged():
    schema = {"type": "string"}
    result = ensure_strict_json_schema(schema)

    assert result == {"type": "string"}


def test_ref_with_invalid_format_is_ignored():
    """A $ref that doesn't start with #/ is silently skipped."""
    schema = {
        "type": "object",
        "properties": {
            "item": {"$ref": "external.json#/Foo", "description": "ext"},
        },
    }
    result = ensure_strict_json_schema(schema)

    # $ref is not resolved, but additionalProperties is still added to root
    assert result["additionalProperties"] is False
    assert result["properties"]["item"]["$ref"] == "external.json#/Foo"


def test_ref_with_missing_path_is_ignored():
    """A $ref pointing to a non-existent path is silently skipped."""
    schema = {
        "type": "object",
        "properties": {
            "item": {"$ref": "#/$defs/Missing", "description": "gone"},
        },
        "$defs": {},
    }
    result = ensure_strict_json_schema(schema)

    assert result["additionalProperties"] is False
    # $ref stays because resolution failed
    assert "$ref" in result["properties"]["item"]


def test_require_all_properties_makes_optional_properties_nullable():
    schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "what to find"},
            "max_results": {"type": "integer", "description": "how many", "default": 5, "minimum": 1},
        },
        "required": ["query"],
    }

    result = ensure_strict_json_schema(schema, require_all_properties=True)

    assert result == {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "what to find"},
            "max_results": {"type": ["integer", "null"], "description": "how many", "default": 5, "minimum": 1},
        },
        "required": ["query", "max_results"],
        "additionalProperties": False,
    }


def test_require_all_properties_wraps_non_scalar_optional_properties_in_any_of():
    schema = {
        "type": "object",
        "properties": {
            "color": {"type": "string", "enum": ["red", "blue"], "description": "a color"},
            "options": {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
            "tags": {"type": "array", "items": {"type": "string"}},
            "ref": {"$ref": "#/$defs/Thing", "description": "a thing"},
        },
        "$defs": {"Thing": {"type": "object", "properties": {"y": {"type": "string"}}, "required": ["y"]}},
    }

    result = ensure_strict_json_schema(schema, require_all_properties=True)

    assert result["properties"] == {
        "color": {"anyOf": [{"type": "string", "enum": ["red", "blue"]}, {"type": "null"}], "description": "a color"},
        "options": {
            "anyOf": [
                {
                    "type": "object",
                    "properties": {"x": {"type": "string"}},
                    "required": ["x"],
                    "additionalProperties": False,
                },
                {"type": "null"},
            ]
        },
        "tags": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]},
        "ref": {"anyOf": [{"$ref": "#/$defs/Thing"}, {"type": "null"}], "description": "a thing"},
    }
    assert result["required"] == ["color", "options", "tags", "ref"]


def test_require_all_properties_keeps_properties_that_already_accept_null():
    already_nullable = {
        "a": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        "b": {"type": ["string", "null"]},
        "c": {"enum": ["x", None]},
        "d": {"const": None},
        "e": {"oneOf": [{"type": "string"}, {"type": "null"}]},
    }
    schema = {"type": "object", "properties": already_nullable}

    result = ensure_strict_json_schema(schema, require_all_properties=True)

    assert result["properties"] == already_nullable
    assert result["required"] == ["a", "b", "c", "d", "e"]


def test_require_all_properties_makes_nested_optional_properties_nullable():
    schema = {
        "type": "object",
        "properties": {"options": {"$ref": "#/$defs/Options"}},
        "required": ["options"],
        "$defs": {
            "Options": {
                "type": "object",
                "properties": {"limit": {"type": "integer", "default": 5}},
            }
        },
    }

    result = ensure_strict_json_schema(schema, require_all_properties=True)

    assert result["properties"] == {"options": {"$ref": "#/$defs/Options"}}
    assert result["$defs"]["Options"] == {
        "type": "object",
        "properties": {"limit": {"type": ["integer", "null"], "default": 5}},
        "required": ["limit"],
        "additionalProperties": False,
    }


def test_require_all_properties_is_idempotent():
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}

    once = ensure_strict_json_schema(schema, require_all_properties=True)

    assert ensure_strict_json_schema(once, require_all_properties=True) == once


def test_drop_null_optional_arguments_drops_unset_optional_arguments():
    schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "max_results": {"type": "integer", "default": 5}},
        "required": ["query"],
    }

    assert drop_null_optional_arguments({"query": "q", "max_results": None}, schema) == {"query": "q"}
    assert drop_null_optional_arguments({"query": "q", "max_results": 3}, schema) == {"query": "q", "max_results": 3}


def test_drop_null_optional_arguments_keeps_nulls_the_original_schema_allows():
    schema = {
        "type": "object",
        "properties": {
            "required_field": {"type": "string"},
            "nullable_field": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        },
        "required": ["required_field"],
    }
    tool_input = {"required_field": None, "nullable_field": None, "unknown_field": None}

    assert drop_null_optional_arguments(tool_input, schema) == tool_input


def test_drop_null_optional_arguments_follows_refs_items_and_optional_objects():
    schema = {
        "type": "object",
        "properties": {
            "options": {"$ref": "#/$defs/Options"},
            "filters": {"type": "array", "items": {"$ref": "#/$defs/Filter"}},
            "maybe_options": {"anyOf": [{"$ref": "#/$defs/Options"}, {"type": "null"}], "default": None},
        },
        "required": ["options", "filters"],
        "$defs": {
            "Options": {"type": "object", "properties": {"limit": {"type": "integer", "default": 5}}},
            "Filter": {
                "type": "object",
                "properties": {"field": {"type": "string"}, "value": {"type": "string", "default": ""}},
                "required": ["field"],
            },
        },
    }
    tool_input = {
        "options": {"limit": None},
        "filters": [{"field": "a", "value": None}, {"field": "b", "value": "x"}],
        "maybe_options": {"limit": None},
    }

    assert drop_null_optional_arguments(tool_input, schema) == {
        "options": {},
        "filters": [{"field": "a"}, {"field": "b", "value": "x"}],
        "maybe_options": {},
    }


def test_drop_null_optional_arguments_does_not_mutate_input():
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    tool_input = {"a": None}

    drop_null_optional_arguments(tool_input, schema)

    assert tool_input == {"a": None}


def test_drop_null_optional_arguments_merges_all_of_and_follows_chained_refs():
    schema = {
        "type": "object",
        "properties": {
            "merged": {"allOf": [{"$ref": "#/$defs/Base"}, {"properties": {"extra": {"type": "string"}}}]},
            "chained": {"$ref": "#/$defs/Alias"},
        },
        "required": ["merged", "chained"],
        "$defs": {
            "Alias": {"$ref": "#/$defs/Base"},
            "Base": {"type": "object", "properties": {"limit": {"type": "integer", "default": 5}}},
        },
    }
    tool_input = {"merged": {"limit": None, "extra": None}, "chained": {"limit": None}}

    assert drop_null_optional_arguments(tool_input, schema) == {"merged": {}, "chained": {}}


def test_drop_null_optional_arguments_stops_on_recursive_refs():
    schema = {
        "type": "object",
        "properties": {"node": {"$ref": "#/$defs/A"}},
        "required": ["node"],
        "$defs": {"A": {"anyOf": [{"$ref": "#/$defs/A"}, {"type": "null"}]}},
    }
    all_of_schema = {"$ref": "#/$defs/B", "$defs": {"B": {"allOf": [{"$ref": "#/$defs/B"}]}}}

    assert drop_null_optional_arguments({"node": {"k": None}}, schema) == {"node": {"k": None}}
    assert drop_null_optional_arguments({"k": None}, all_of_schema) == {"k": None}


def test_drop_null_optional_arguments_uses_only_the_union_variant_that_fits():
    schema = {
        "type": "object",
        "properties": {
            "pick": {
                "anyOf": [
                    {"type": "object", "properties": {"a": {"type": "string"}, "shared": {"type": "string"}}},
                    {
                        "type": "object",
                        "properties": {"b": {"type": "string"}, "shared": {"type": "string"}},
                        "required": ["shared"],
                    },
                ]
            }
        },
        "required": ["pick"],
    }

    assert drop_null_optional_arguments({"pick": {"a": "x", "shared": None}}, schema) == {"pick": {"a": "x"}}
    assert drop_null_optional_arguments({"pick": {"b": "x", "shared": None}}, schema) == {
        "pick": {"b": "x", "shared": None}
    }
    assert drop_null_optional_arguments({"pick": {"shared": None}}, schema) == {"pick": {"shared": None}}


def test_require_all_properties_adds_null_to_type_lists():
    schema = {"type": "object", "properties": {"a": {"type": ["string", "integer"]}}}

    result = ensure_strict_json_schema(schema, require_all_properties=True)

    assert result["properties"] == {"a": {"type": ["string", "integer", "null"]}}


def test_require_all_properties_keeps_object_annotations_on_the_outer_node():
    schema = {
        "type": "object",
        "properties": {"o": {"type": "object", "properties": {}, "default": {}, "title": "O"}},
    }

    result = ensure_strict_json_schema(schema, require_all_properties=True)

    assert result["properties"]["o"] == {
        "anyOf": [
            {"type": "object", "properties": {}, "additionalProperties": False, "required": []},
            {"type": "null"},
        ],
        "default": {},
        "title": "O",
    }


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        ({"type": "object", "properties": {}}, False),
        ({"type": "object", "properties": {"a": {}, "b": {}}, "required": ["b", "a"]}, False),
        ({"type": "object", "properties": {"a": {"type": ["string", "null"]}}}, False),
        ({"type": "object", "properties": {"a": {"type": "string"}}}, True),
        (
            {
                "type": "object",
                "properties": {"o": {"$ref": "#/$defs/O"}},
                "required": ["o"],
                "$defs": {"O": {"type": "object", "properties": {"k": {"type": "string"}}}},
            },
            True,
        ),
    ],
)
def test_has_optional_property(schema, expected):
    assert has_optional_property(schema) is expected


def test_drop_null_optional_arguments_uses_own_required_for_ref_with_properties():
    schema = {
        "type": "object",
        "properties": {"o": {"$ref": "#/$defs/O", "properties": {"k": {"type": "string"}}}},
        "required": ["o"],
        "$defs": {"O": {"type": "object", "properties": {"k": {"type": "string"}}, "required": ["k"]}},
    }

    assert drop_null_optional_arguments({"o": {"k": None}}, schema) == {"o": {}}
