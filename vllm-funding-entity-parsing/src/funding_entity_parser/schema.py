"""PyArrow types and boundary validators for the six extraction columns appended to each row.

Outer list of `extracted_funders` parallels the row's statements (one entry per
statement). Inner list is the funders array the model emitted for that statement
(empty list means no funders found; null entry in outer list means parse or
request failure; check `extraction_error` at the same index).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Sequence

import pyarrow as pa
import pyarrow.parquet as pq


class SchemaValidationError(ValueError):
    """Raised when an input Parquet schema violates extraction column invariants."""


class TextFieldMode(str, Enum):
    """Supported Arrow representations for the input text_field column."""

    LIST_OF_STRINGS = "list_of_strings"
    SCALAR_STRING = "scalar_string"


@dataclass(frozen=True, slots=True)
class InputSchemaInfo:
    """Validated input Parquet contract discovered before loading any GPU model."""

    input_schema: pa.Schema
    output_schema: pa.Schema
    text_field: str
    text_field_mode: TextFieldMode
    row_id_fields: tuple[str, ...]


def award_struct_type() -> pa.DataType:
    return pa.struct(
        [
            pa.field("award_ids", pa.list_(pa.string())),
            pa.field("funding_scheme", pa.list_(pa.string())),
            pa.field("award_title", pa.list_(pa.string())),
        ]
    )


def funder_struct_type() -> pa.DataType:
    return pa.struct(
        [
            pa.field("funder_name", pa.string()),
            pa.field("awards", pa.list_(award_struct_type())),
        ]
    )


def extracted_funders_type() -> pa.DataType:
    """list-of-list-of-funder-struct, parallel-indexed with input statements."""
    return pa.list_(pa.list_(funder_struct_type()))


EXTRACTION_COLUMNS: list[tuple[str, pa.DataType]] = [
    ("extracted_funders", extracted_funders_type()),
    ("extraction_raw", pa.list_(pa.string())),
    ("extraction_error", pa.list_(pa.string())),
    ("extraction_latency_ms", pa.list_(pa.float64())),
    ("extraction_prompt_tokens", pa.list_(pa.int64())),
    ("extraction_completion_tokens", pa.list_(pa.int64())),
]

_EXTRACTION_COLUMN_NAMES = frozenset(name for name, _ in EXTRACTION_COLUMNS)


def _is_string_type(arrow_type: pa.DataType) -> bool:
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return True
    is_string_view = getattr(pa.types, "is_string_view", None)
    return bool(callable(is_string_view) and is_string_view(arrow_type))


def _is_list_type(arrow_type: pa.DataType) -> bool:
    if (
        pa.types.is_list(arrow_type)
        or pa.types.is_large_list(arrow_type)
        or pa.types.is_fixed_size_list(arrow_type)
    ):
        return True
    is_list_view = getattr(pa.types, "is_list_view", None)
    is_large_list_view = getattr(pa.types, "is_large_list_view", None)
    return bool(
        (callable(is_list_view) and is_list_view(arrow_type))
        or (callable(is_large_list_view) and is_large_list_view(arrow_type))
    )


def output_schema_with_extraction(input_schema: pa.Schema) -> pa.Schema:
    """Append the six extraction columns to an input Parquet schema, rejecting duplicates."""
    existing = set(input_schema.names)
    duplicates = [name for name, _ in EXTRACTION_COLUMNS if name in existing]
    if duplicates:
        raise SchemaValidationError(
            f"Input schema already contains extraction column(s): {', '.join(duplicates)}"
        )

    fields = list(input_schema)
    for name, typ in EXTRACTION_COLUMNS:
        fields.append(pa.field(name, typ))
    return pa.schema(fields)


def classify_text_field(input_schema: pa.Schema, text_field: str) -> TextFieldMode:
    """Classify input text_field as list<string> or scalar string, rejecting other types."""
    if text_field not in input_schema.names:
        raise SchemaValidationError(f"Input schema is missing text_field {text_field!r}")
    field_type = input_schema.field(text_field).type
    if _is_string_type(field_type):
        return TextFieldMode.SCALAR_STRING
    if _is_list_type(field_type) and _is_string_type(field_type.value_type):
        return TextFieldMode.LIST_OF_STRINGS
    raise SchemaValidationError(
        f"Unsupported Arrow type for text_field {text_field!r}: {field_type} "
        "(expected string or list<string>)"
    )


def validate_input_schema(
    input_schema: pa.Schema,
    *,
    text_field: str,
    row_id_fields: Sequence[str],
) -> InputSchemaInfo:
    """Validate text_field type, row_id_fields presence, and output column collisions."""
    if not row_id_fields:
        raise SchemaValidationError("row_id_fields must contain at least one column")
    missing_keys = [name for name in row_id_fields if name not in input_schema.names]
    if missing_keys:
        raise SchemaValidationError(
            f"Input schema is missing row_id_fields: {', '.join(missing_keys)}"
        )
    text_field_mode = classify_text_field(input_schema, text_field)
    output_schema = output_schema_with_extraction(input_schema)
    return InputSchemaInfo(
        input_schema=input_schema,
        output_schema=output_schema,
        text_field=text_field,
        text_field_mode=text_field_mode,
        row_id_fields=tuple(row_id_fields),
    )


def inspect_input_schema(
    path: str | Path,
    *,
    text_field: str,
    row_id_fields: Sequence[str],
) -> InputSchemaInfo:
    """Read Parquet schema metadata and validate text_field, keys, and extraction columns."""
    input_schema = pq.ParquetFile(str(path)).schema_arrow
    return validate_input_schema(
        input_schema,
        text_field=text_field,
        row_id_fields=row_id_fields,
    )
