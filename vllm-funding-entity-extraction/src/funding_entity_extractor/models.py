"""Structured extraction models, pipeline prompt types, and RFC 8259 JSON parsers."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
from typing import Any, Literal, Optional, TypeAlias

import orjson
from pydantic import BaseModel, ConfigDict, Field

from .tokenization import strip_inkling_envelope as _strip_inkling_envelope

StopReason = Literal["stop", "length", "loop_guard", "error"]


class Award(BaseModel):
    model_config = ConfigDict(extra="ignore")
    award_ids: list[str] = Field(default_factory=list)
    funding_scheme: list[str] = Field(default_factory=list)
    award_title: list[str] = Field(default_factory=list)


class Funder(BaseModel):
    model_config = ConfigDict(extra="ignore")
    funder_name: Optional[str] = None
    awards: list[Award] = Field(default_factory=list)


@dataclass
class StatementExtraction:
    """Per-statement extraction result, used by the public API and CLI."""

    funders: Optional[list[Funder]]
    raw: str
    error: Optional[str]
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True, slots=True)
class TokenPrompt:
    """Pre-encoded token-ID prompt for offline engines and batched /v1/completions."""

    token_ids: tuple[int, ...]
    stop_token_ids: tuple[int, ...] = ()

    @property
    def token_count(self) -> int:
        return len(self.token_ids)


@dataclass(frozen=True, slots=True)
class ChatPrompt:
    """Message-level prompt for /v1/chat/completions endpoints without local tokenizers."""

    messages: tuple[dict[str, str], ...]
    chat_template_kwargs: tuple[tuple[str, object], ...] = ()
    stop_token_ids: tuple[int, ...] = ()

    def chat_template_kwargs_dict(self) -> dict[str, object]:
        return dict(self.chat_template_kwargs)


EncodedPrompt: TypeAlias = TokenPrompt | ChatPrompt


@dataclass(frozen=True, slots=True)
class EncodedRequest:
    """Single deduplicated work unit ready for any inference backend."""

    unique_idx: int
    statement: str
    prompt: EncodedPrompt
    prompt_token_count: int
    max_tokens: int
    temperature: float
    is_long_context: bool

    def __post_init__(self) -> None:
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.prompt_token_count < 0:
            raise ValueError("prompt_token_count must be non-negative")
        if isinstance(self.prompt, TokenPrompt) and self.prompt_token_count != len(self.prompt.token_ids):
            raise ValueError(
                "prompt_token_count must match len(TokenPrompt.token_ids)"
            )


@dataclass(frozen=True, slots=True)
class RawGeneration:
    """Unparsed backend output for one EncodedRequest."""

    unique_idx: int
    raw_text: str
    error: str | None
    stop_reason: StopReason
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True, slots=True)
class ParsedStatement:
    """Validated Arrow-ready extraction record shared by Parquet sink, cache, and eval."""

    funders_dicts: list[dict[str, Any]] | None
    raw_text: str
    error: str | None
    stop_reason: StopReason
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    strict_json_ok: bool
    cacheable: bool = False

    def to_public(self) -> StatementExtraction:
        """Materialize Pydantic Funder and Award objects for the public Python API."""
        funders: Optional[list[Funder]] = None
        if self.funders_dicts is not None:
            funders = [
                Funder.model_construct(
                    funder_name=funder["funder_name"],
                    awards=[
                        Award.model_construct(
                            award_ids=list(award["award_ids"]),
                            funding_scheme=list(award["funding_scheme"]),
                            award_title=list(award["award_title"]),
                        )
                        for award in funder["awards"]
                    ],
                )
                for funder in self.funders_dicts
            ]
        return StatementExtraction(
            funders=funders,
            raw=self.raw_text,
            error=self.error,
            latency_ms=self.latency_ms,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
        )


_CODEFENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)
_EVAL_CODE_BLOCK_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL)
_AWARD_LIST_FIELDS = ("award_ids", "funding_scheme", "award_title")


def _strip_codefence(text: str) -> str:
    match = _CODEFENCE_RE.match(text)
    return match.group(1) if match else text


def _coerce_optional_str(value: Any, *, field_name: str) -> tuple[str | None, bool]:
    """Return (coerced_value, was_strict_type) or raise ValueError on illegal values."""
    if value is None:
        return None, True
    if isinstance(value, str):
        return value, True
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be bool")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError(f"{field_name} must be finite")
        return str(value), False
    raise ValueError(f"{field_name} expected string or null, got {type(value).__name__}")


def _coerce_str_list(value: Any, *, field_name: str) -> tuple[list[str], bool]:
    """Return (coerced_list, was_strict_type) or raise ValueError on illegal elements."""
    if value is None:
        return [], False
    if not isinstance(value, list):
        raise ValueError(f"{field_name} expected list, got {type(value).__name__}")

    out: list[str] = []
    strict = True
    for elem in value:
        if elem is None:
            strict = False
            continue
        if isinstance(elem, str):
            out.append(elem)
            continue
        if isinstance(elem, bool):
            raise ValueError(f"{field_name} element cannot be bool")
        if isinstance(elem, (int, float)):
            if not math.isfinite(elem):
                raise ValueError(f"{field_name} element must be finite")
            out.append(str(elem))
            strict = False
            continue
        raise ValueError(f"{field_name} element expected string, got {type(elem).__name__}")
    return out, strict


def _normalize_funders_array(obj: list[Any]) -> tuple[list[dict[str, Any]], bool]:
    """Normalize parsed JSON list into Arrow-ready funder dicts and strict schema flag."""
    normalized: list[dict[str, Any]] = []
    strict_schema = True

    for item in obj:
        if not isinstance(item, dict):
            raise ValueError(f"expected funder object, got {type(item).__name__}")

        if "funder_name" not in item:
            strict_schema = False
        funder_name, name_strict = _coerce_optional_str(
            item.get("funder_name"),
            field_name="funder_name",
        )
        if not name_strict:
            strict_schema = False

        raw_awards = item.get("awards")
        if "awards" not in item or raw_awards is None:
            strict_schema = False
            raw_awards = []
        elif not isinstance(raw_awards, list):
            raise ValueError(f"awards expected list, got {type(raw_awards).__name__}")

        awards_out: list[dict[str, list[str]]] = []
        for raw_award in raw_awards:
            if not isinstance(raw_award, dict):
                raise ValueError(f"expected award object, got {type(raw_award).__name__}")
            award_dict: dict[str, list[str]] = {}
            for field_name in _AWARD_LIST_FIELDS:
                if field_name not in raw_award:
                    strict_schema = False
                    award_dict[field_name] = []
                    continue
                coerced_list, field_strict = _coerce_str_list(
                    raw_award[field_name],
                    field_name=field_name,
                )
                if not field_strict:
                    strict_schema = False
                award_dict[field_name] = coerced_list
            awards_out.append(award_dict)

        normalized.append({"funder_name": funder_name, "awards": awards_out})

    return normalized, strict_schema


def parse_funders_dicts(
    raw: str,
    *,
    strip_inkling_envelope: bool = False,
    stop_reason: StopReason = "stop",
) -> tuple[list[dict[str, Any]] | None, str | None, bool]:
    """Parse raw output with strict RFC 8259 orjson into Arrow-ready dicts.

    Returns (funders_dicts, error_message, strict_json_ok). Coerces finite non-bool
    int and float values in funder_name and award string lists to str and drops None
    items inside lists while rejecting booleans, nested containers, and NaN/Infinity.
    """
    text = _strip_inkling_envelope(raw) if strip_inkling_envelope else raw
    stripped = text.strip()
    if stripped.startswith("["):
        candidate = stripped
        used_codefence = False
    else:
        candidate = _strip_codefence(stripped).strip()
        used_codefence = candidate != stripped

    try:
        obj = orjson.loads(candidate)
    except ValueError as exc:
        if stop_reason == "length":
            return None, f"ParseError: truncated at max_tokens: {exc}", False
        if stop_reason == "loop_guard":
            return None, f"ParseError: aborted by loop guard: {exc}", False
        return None, f"ParseError: invalid JSON: {exc}", False

    if not isinstance(obj, list):
        return None, f"ParseError: expected JSON array, got {type(obj).__name__}", False

    try:
        funders_dicts, strict_schema = _normalize_funders_array(obj)
    except ValueError as exc:
        return None, f"ParseError: schema mismatch: {exc}", False

    strict_json_ok = (not used_codefence) and strict_schema
    return funders_dicts, None, strict_json_ok


def parse_funders_json(raw: str) -> tuple[Optional[list[Funder]], Optional[str]]:
    """Parse model output into a list of Pydantic Funder objects."""
    funders_dicts, error, _ = parse_funders_dicts(raw)
    if error is not None or funders_dicts is None:
        return None, error

    funders = [
        Funder.model_construct(
            funder_name=funder["funder_name"],
            awards=[
                Award.model_construct(
                    award_ids=award["award_ids"],
                    funding_scheme=award["funding_scheme"],
                    award_title=award["award_title"],
                )
                for award in funder["awards"]
            ],
        )
        for funder in funders_dicts
    ]
    return funders, None


def _eval_coerce_to_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [v if isinstance(v, str) else str(v) for v in val if v is not None and v != ""]
    if val == "":
        return []
    return [val if isinstance(val, str) else str(val)]


def _eval_parse_funder(raw_funder: dict[str, Any]) -> dict[str, Any]:
    awards: list[dict[str, list[str]]] = []
    if "awards" in raw_funder and isinstance(raw_funder["awards"], list):
        for raw_award in raw_funder["awards"]:
            if isinstance(raw_award, dict):
                awards.append(
                    {
                        "award_ids": _eval_coerce_to_list(raw_award.get("award_ids")),
                        "funding_scheme": _eval_coerce_to_list(raw_award.get("funding_scheme")),
                        "award_title": _eval_coerce_to_list(raw_award.get("award_title")),
                    }
                )
    elif "award_ids" in raw_funder:
        awards.append(
            {
                "award_ids": _eval_coerce_to_list(raw_funder.get("award_ids")),
                "funding_scheme": _eval_coerce_to_list(raw_funder.get("funding_scheme")),
                "award_title": _eval_coerce_to_list(raw_funder.get("award_title")),
            }
        )

    name = raw_funder.get("funder_name")
    if name is not None and not isinstance(name, str):
        name = str(name)
    return {"funder_name": name, "awards": awards}


def extract_eval_funders(predicted_text: str) -> tuple[list[dict[str, Any]], bool]:
    """Derive predicted_funders and json_ok matching funding_reward.extract_funders_from_text.

    Always returns a JSON-serializable list (never None) so evaluate.py consistency
    assertions and award_ownership scoring never fail on non-strict rows.
    """
    if not predicted_text or not predicted_text.strip():
        return [], False

    match = _EVAL_CODE_BLOCK_RE.search(predicted_text)
    candidate = match.group(1).strip() if match else predicted_text.strip()

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return [], False

    if isinstance(parsed, dict):
        if "funders" in parsed:
            inner = parsed["funders"]
            if not isinstance(inner, list) or any(not isinstance(item, dict) for item in inner):
                return [], False
            return [_eval_parse_funder(item) for item in inner], True
        if "funder_name" in parsed or "awards" in parsed or "award_ids" in parsed:
            return [_eval_parse_funder(parsed)], True
        return [], False

    if isinstance(parsed, list):
        if any(not isinstance(item, dict) for item in parsed):
            return [], False
        return [_eval_parse_funder(item) for item in parsed], True

    return [], False
