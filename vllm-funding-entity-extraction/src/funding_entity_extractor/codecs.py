"""Pure-CPU bijective Compact-Tuple v1 (CT1) wire codec and manifest detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal, Mapping, Sequence

import orjson

WireCodecKind = Literal["json", "ct1"]
PromptTemplateKind = Literal["stock_137", "ct1_b64"]

VALID_WIRE_CODECS: frozenset[str] = frozenset(("json", "ct1"))
VALID_PROMPT_TEMPLATES: frozenset[str] = frozenset(("stock_137", "ct1_b64"))
WIRE_CODEC_MANIFEST_FILENAME = "wire_codec.json"


@dataclass(frozen=True, slots=True)
class WireCodecManifest:
    """Typed checkpoint manifest parsed from wire_codec.json."""

    wire_codec: WireCodecKind = "json"
    prompt_template: PromptTemplateKind = "stock_137"
    version: int = 1

    def __post_init__(self) -> None:
        if self.wire_codec not in VALID_WIRE_CODECS:
            raise ValueError(f"Unsupported wire_codec {self.wire_codec!r}")
        if self.prompt_template not in VALID_PROMPT_TEMPLATES:
            raise ValueError(f"Unsupported prompt_template {self.prompt_template!r}")
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version <= 0:
            raise ValueError(f"WireCodecManifest version must be a positive int, got {self.version!r}")


def _validate_str_list(value: Any, *, field_name: str) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field_name} expected list of strings, got {type(value).__name__}")
    out: list[str] = []
    for elem in value:
        if not isinstance(elem, str):
            raise ValueError(
                f"{field_name} element expected str, got {type(elem).__name__}"
            )
        out.append(elem)
    return out


def _validate_decoded_str_list(value: Any, *, field_name: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{field_name} expected JSON array of strings, got {type(value).__name__}")
    for elem in value:
        if not isinstance(elem, str):
            raise ValueError(
                f"{field_name} element expected str, got {type(elem).__name__}"
            )
    return list(value)


def _canonical_blank_award() -> dict[str, list[str]]:
    return {"award_ids": [], "funding_scheme": [], "award_title": []}


def _encode_award_tuple(award: Mapping[str, Any]) -> list[list[str]]:
    if not isinstance(award, Mapping):
        raise ValueError(f"Expected award mapping, got {type(award).__name__}")
    award_ids = _validate_str_list(award.get("award_ids", ()), field_name="award_ids")
    funding_scheme = _validate_str_list(
        award.get("funding_scheme", ()), field_name="funding_scheme"
    )
    award_title = _validate_str_list(award.get("award_title", ()), field_name="award_title")

    if award_title:
        return [award_ids, funding_scheme, award_title]
    if funding_scheme:
        return [award_ids, funding_scheme]
    if award_ids:
        return [award_ids]
    return []


def _decode_award_tuple(raw_award: Any) -> dict[str, list[str]]:
    if not isinstance(raw_award, list):
        raise ValueError(f"Expected CT1 award tuple array, got {type(raw_award).__name__}")
    length = len(raw_award)
    if length > 3:
        raise ValueError(f"CT1 award tuple has invalid length {length} (expected 0..3)")
    if length == 0:
        return _canonical_blank_award()
    award_ids = _validate_decoded_str_list(raw_award[0], field_name="award_ids")
    funding_scheme = (
        _validate_decoded_str_list(raw_award[1], field_name="funding_scheme")
        if length >= 2
        else []
    )
    award_title = (
        _validate_decoded_str_list(raw_award[2], field_name="award_title")
        if length == 3
        else []
    )
    return {
        "award_ids": award_ids,
        "funding_scheme": funding_scheme,
        "award_title": award_title,
    }


def _encode_funder_entry(funder: Mapping[str, Any]) -> list[Any]:
    if not isinstance(funder, Mapping):
        raise ValueError(f"Expected funder mapping, got {type(funder).__name__}")
    name = funder.get("funder_name")
    if name is not None and not isinstance(name, str):
        raise ValueError(f"funder_name expected str or None, got {type(name).__name__}")

    raw_awards = funder.get("awards", ())
    if isinstance(raw_awards, (str, bytes)) or not isinstance(raw_awards, Sequence):
        raise ValueError(f"awards expected sequence of mappings, got {type(raw_awards).__name__}")

    if len(raw_awards) == 0:
        return [name, []]

    if len(raw_awards) == 1:
        a0 = raw_awards[0]
        if not isinstance(a0, Mapping):
            raise ValueError(f"Expected award mapping, got {type(a0).__name__}")
        award_ids = _validate_str_list(a0.get("award_ids", ()), field_name="award_ids")
        funding_scheme = _validate_str_list(
            a0.get("funding_scheme", ()), field_name="funding_scheme"
        )
        award_title = _validate_str_list(a0.get("award_title", ()), field_name="award_title")

        if not funding_scheme and not award_title:
            if not award_ids:
                return [name]
            if len(award_ids) == 1:
                return [name, award_ids[0]]
            return [name, award_ids]
        return [name, [_encode_award_tuple(a0)]]

    return [name, [_encode_award_tuple(a) for a in raw_awards]]


_ALLOWED_FUNDER_KEYS: frozenset[str] = frozenset(("funder_name", "awards"))
_ALLOWED_AWARD_KEYS: frozenset[str] = frozenset(("award_ids", "funding_scheme", "award_title"))


def _decode_funder_mapping(entry: Mapping[str, Any]) -> dict[str, Any]:
    if "funder_name" not in entry:
        raise ValueError("Canonical funder object missing required 'funder_name' key")
    unknown_keys = set(entry.keys()) - _ALLOWED_FUNDER_KEYS
    if unknown_keys:
        raise ValueError(f"Canonical funder object has unknown keys: {sorted(unknown_keys)}")

    name = entry["funder_name"]
    if name is not None and not isinstance(name, str):
        raise ValueError(f"Canonical funder_name expected str or null, got {type(name).__name__}")

    if "awards" not in entry:
        return {"funder_name": name, "awards": [_canonical_blank_award()]}

    raw_awards = entry["awards"]
    if not isinstance(raw_awards, list):
        raise ValueError(f"Canonical awards expected JSON array, got {type(raw_awards).__name__}")

    canonical_awards: list[dict[str, list[str]]] = []
    for raw_award in raw_awards:
        if not isinstance(raw_award, Mapping):
            raise ValueError(
                f"Canonical award entry expected JSON object, got {type(raw_award).__name__}"
            )
        unknown_award_keys = set(raw_award.keys()) - _ALLOWED_AWARD_KEYS
        if unknown_award_keys:
            raise ValueError(
                f"Canonical award object has unknown keys: {sorted(unknown_award_keys)}"
            )
        award_ids = _validate_decoded_str_list(
            raw_award.get("award_ids", []), field_name="award_ids"
        )
        funding_scheme = _validate_decoded_str_list(
            raw_award.get("funding_scheme", []), field_name="funding_scheme"
        )
        award_title = _validate_decoded_str_list(
            raw_award.get("award_title", []), field_name="award_title"
        )
        canonical_awards.append(
            {
                "award_ids": award_ids,
                "funding_scheme": funding_scheme,
                "award_title": award_title,
            }
        )
    return {"funder_name": name, "awards": canonical_awards}


def _decode_funder_entry(entry: Any) -> dict[str, Any]:
    if not isinstance(entry, list):
        # Accept canonical JSON funder dicts emitted on out-of-distribution prompts.
        if isinstance(entry, Mapping):
            return _decode_funder_mapping(entry)
        raise ValueError(f"Expected CT1 funder array, got {type(entry).__name__}")
    if len(entry) not in (1, 2):
        raise ValueError(f"CT1 funder array has invalid length {len(entry)} (expected 1 or 2)")

    name = entry[0]
    if name is not None and not isinstance(name, str):
        raise ValueError(f"CT1 funder_name expected str or null, got {type(name).__name__}")

    if len(entry) == 1:
        return {"funder_name": name, "awards": [_canonical_blank_award()]}

    slot1 = entry[1]
    if isinstance(slot1, str):
        return {
            "funder_name": name,
            "awards": [{"award_ids": [slot1], "funding_scheme": [], "award_title": []}],
        }

    if not isinstance(slot1, list):
        raise ValueError(
            f"CT1 funder slot 1 expected str or array, got {type(slot1).__name__}"
        )

    if len(slot1) == 0:
        return {"funder_name": name, "awards": []}

    first = slot1[0]
    if isinstance(first, str):
        award_ids = _validate_decoded_str_list(slot1, field_name="award_ids")
        return {
            "funder_name": name,
            "awards": [{"award_ids": award_ids, "funding_scheme": [], "award_title": []}],
        }

    if isinstance(first, list):
        awards = [_decode_award_tuple(item) for item in slot1]
        return {"funder_name": name, "awards": awards}

    raise ValueError(
        f"CT1 funder slot 1 array elements expected str or array, got {type(first).__name__}"
    )


class CompactTupleV1Codec:
    """Bijective Compact-Tuple v1 (CT1) codec between canonical funder JSON and compact arrays."""

    name: ClassVar[WireCodecKind] = "ct1"

    @classmethod
    def encode(cls, funders: Sequence[Mapping[str, Any]]) -> str:
        """Encode canonical funder dicts into compact UTF-8 CT1 JSON."""
        if isinstance(funders, (str, bytes)) or not isinstance(funders, Sequence):
            raise ValueError(f"Expected sequence of funders, got {type(funders).__name__}")
        encoded = [_encode_funder_entry(funder) for funder in funders]
        return orjson.dumps(encoded).decode("utf-8")

    @classmethod
    def decode_to_dicts(cls, raw_text: str) -> list[dict[str, Any]]:
        """Strictly parse and validate CT1 text into canonical funder dicts."""
        if not isinstance(raw_text, str):
            raise ValueError(f"CT1 input expected str, got {type(raw_text).__name__}")
        parsed = orjson.loads(raw_text)
        if not isinstance(parsed, list):
            raise ValueError(f"CT1 top-level expected JSON array, got {type(parsed).__name__}")
        return [_decode_funder_entry(entry) for entry in parsed]

    @classmethod
    def decode_to_canonical_json(cls, raw_text: str) -> str:
        """Strictly decode CT1 text into compact canonical RFC 8259 JSON."""
        funders = cls.decode_to_dicts(raw_text)
        return orjson.dumps(funders).decode("utf-8")


def encode_funders_to_ct1(funders: Sequence[Mapping[str, Any]]) -> str:
    """Encode canonical funder dicts to compact CT1 wire text."""
    return CompactTupleV1Codec.encode(funders)


def decode_ct1_to_dicts(raw_text: str) -> list[dict[str, Any]]:
    """Decode and strictly validate CT1 wire text to canonical funder dicts."""
    return CompactTupleV1Codec.decode_to_dicts(raw_text)


def decode_ct1_to_canonical_json(raw_text: str) -> str:
    """Decode and strictly validate CT1 wire text to canonical RFC 8259 JSON."""
    return CompactTupleV1Codec.decode_to_canonical_json(raw_text)


def normalize_wire_generation_text(raw_text: str, wire_codec: WireCodecKind) -> str:
    """Normalize raw model output to canonical JSON according to wire_codec."""
    if wire_codec == "json":
        return raw_text
    if wire_codec == "ct1":
        return decode_ct1_to_canonical_json(raw_text)
    raise ValueError(f"Unsupported wire_codec {wire_codec!r}")


def salvage_truncated_ct1(raw_text: str) -> str | None:
    """Salvage complete leading funder records from truncated or looped CT1 output.

    Returns compact canonical CT1 text if valid CT1 or >=1 complete leading funder
    records can be recovered (with exact duplicate records collapsed while keeping
    first-seen order), or None when nothing valid can be salvaged.
    """
    if not isinstance(raw_text, str):
        return None

    stripped = raw_text.strip()
    if "<|" in stripped:
        from .tokenization import strip_inkling_envelope

        cleaned = strip_inkling_envelope(stripped).strip()
    else:
        cleaned = stripped

    if not cleaned:
        return None

    try:
        funders = CompactTupleV1Codec.decode_to_dicts(cleaned)
    except ValueError:
        funders = None
    if funders is not None:
        return CompactTupleV1Codec.encode(funders)

    if cleaned == "[]":
        return "[]"

    if not cleaned.startswith("["):
        return None

    n = len(cleaned)
    i = 1
    while i < n and cleaned[i].isspace():
        i += 1
    if i >= n or cleaned[i] != "[":
        return None

    salvaged_dicts: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    while i < n:
        while i < n and cleaned[i].isspace():
            i += 1
        if i >= n or cleaned[i] != "[":
            break

        start = i
        depth = 0
        in_quotes = False
        escape = False
        rec_end = -1

        while i < n:
            ch = cleaned[i]
            if in_quotes:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_quotes = False
            else:
                if ch == '"':
                    in_quotes = True
                elif ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0:
                        rec_end = i + 1
                        i += 1
                        break
            i += 1

        if rec_end == -1:
            break

        rec_str = cleaned[start:rec_end]
        try:
            decoded = CompactTupleV1Codec.decode_to_dicts(f"[{rec_str}]")
        except ValueError:
            break

        if len(decoded) != 1:
            break

        funder_dict = decoded[0]
        dedup_key = CompactTupleV1Codec.encode([funder_dict])
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            salvaged_dicts.append(funder_dict)

        while i < n and cleaned[i].isspace():
            i += 1
        if i < n and cleaned[i] == ",":
            i += 1
            continue
        break

    if salvaged_dicts:
        return CompactTupleV1Codec.encode(salvaged_dicts)
    return None


def read_model_wire_manifest(
    model_path_or_repo: str | Path | None,
    default_wire_codec: WireCodecKind = "json",
    default_prompt_template: PromptTemplateKind = "stock_137",
) -> WireCodecManifest:
    """Read wire_codec.json from a local model directory, falling back to defaults."""
    if default_wire_codec not in VALID_WIRE_CODECS:
        raise ValueError(f"Unsupported default wire_codec {default_wire_codec!r}")
    if default_prompt_template not in VALID_PROMPT_TEMPLATES:
        raise ValueError(f"Unsupported default prompt_template {default_prompt_template!r}")

    fallback = WireCodecManifest(
        wire_codec=default_wire_codec,
        prompt_template=default_prompt_template,
    )
    if model_path_or_repo is None:
        return fallback
    raw_path = str(model_path_or_repo).strip()
    if not raw_path:
        return fallback

    model_dir = Path(raw_path)
    manifest_bytes: bytes | None = None
    manifest_label = str(model_dir / WIRE_CODEC_MANIFEST_FILENAME)
    if model_dir.is_dir():
        manifest_path = model_dir / WIRE_CODEC_MANIFEST_FILENAME
        if not manifest_path.is_file():
            return fallback
        manifest_bytes = manifest_path.read_bytes()
    elif "/" in raw_path and not model_dir.exists():
        try:
            from huggingface_hub import hf_hub_download

            downloaded = Path(
                hf_hub_download(
                    repo_id=raw_path,
                    filename=WIRE_CODEC_MANIFEST_FILENAME,
                )
            )
            manifest_label = str(downloaded)
            manifest_bytes = downloaded.read_bytes()
        except Exception:
            return fallback
    else:
        return fallback

    data = orjson.loads(manifest_bytes)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid {WIRE_CODEC_MANIFEST_FILENAME} in {manifest_label}: expected JSON object")

    raw_codec = data.get("wire_codec")
    if raw_codec == "json":
        codec: WireCodecKind = "json"
    elif raw_codec == "ct1":
        codec = "ct1"
    else:
        raise ValueError(
            f"Invalid wire_codec {raw_codec!r} in {manifest_label}; expected 'json' or 'ct1'"
        )

    raw_template = data.get("prompt_template")
    if raw_template is None:
        prompt_template: PromptTemplateKind = (
            "ct1_b64" if codec == "ct1" else default_prompt_template
        )
    elif raw_template == "stock_137":
        prompt_template = "stock_137"
    elif raw_template == "ct1_b64":
        prompt_template = "ct1_b64"
    else:
        raise ValueError(
            f"Invalid prompt_template {raw_template!r} in {manifest_label}; "
            "expected 'stock_137' or 'ct1_b64'"
        )

    raw_version = data.get("version", 1)
    if isinstance(raw_version, bool) or not isinstance(raw_version, int) or raw_version <= 0:
        raise ValueError(
            f"Invalid version {raw_version!r} in {manifest_label}; expected positive int"
        )

    return WireCodecManifest(
        wire_codec=codec,
        prompt_template=prompt_template,
        version=raw_version,
    )


def detect_model_wire_codec(
    model_path_or_repo: str | Path | None,
    default: WireCodecKind = "json",
) -> WireCodecKind:
    """Detect wire codec from local model directory's wire_codec.json if present."""
    return read_model_wire_manifest(
        model_path_or_repo,
        default_wire_codec=default,
    ).wire_codec


def detect_model_prompt_template(
    model_path_or_repo: str | Path | None,
    default: PromptTemplateKind = "stock_137",
) -> PromptTemplateKind:
    """Detect prompt template from local model directory's wire_codec.json if present."""
    return read_model_wire_manifest(
        model_path_or_repo,
        default_prompt_template=default,
    ).prompt_template


__all__ = [
    "CompactTupleV1Codec",
    "PromptTemplateKind",
    "VALID_PROMPT_TEMPLATES",
    "VALID_WIRE_CODECS",
    "WIRE_CODEC_MANIFEST_FILENAME",
    "WireCodecKind",
    "WireCodecManifest",
    "decode_ct1_to_canonical_json",
    "decode_ct1_to_dicts",
    "detect_model_prompt_template",
    "detect_model_wire_codec",
    "encode_funders_to_ct1",
    "normalize_wire_generation_text",
    "read_model_wire_manifest",
    "salvage_truncated_ct1",
]
