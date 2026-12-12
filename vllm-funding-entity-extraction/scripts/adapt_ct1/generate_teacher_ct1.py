#!/usr/bin/env python3
"""Curate a zero-leakage 24-language + ArXiv pool and generate 100% v5-teacher CT1 targets."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable
import functools
import gc
import gzip
import importlib.util
import io
import json
import logging
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from typing import Any, Iterator, Mapping, Sequence

import orjson
import pyarrow.parquet as pq


def _ensure_package_on_sys_path() -> None:
    src_dir = Path(__file__).resolve().parents[2] / "src"
    if (src_dir / "funding_entity_extractor" / "codecs.py").is_file():
        src_str = str(src_dir)
        if src_str not in sys.path:
            sys.path.insert(0, src_str)


_ensure_package_on_sys_path()

from funding_entity_extractor.backends import BackendConnectionSpec, InferenceBackend, open_backend
from funding_entity_extractor.codecs import CompactTupleV1Codec
from funding_entity_extractor.models import ParsedStatement
from funding_entity_extractor.planner import WindowLimits, WindowPlanner, finalize_window_outputs
from funding_entity_extractor.profiles import AssistantPrefillMode, get_profile
from funding_entity_extractor.tokenization import (
    InklingPromptEncoder,
    TokenPromptEncoder,
    strip_inkling_envelope,
)

try:
    from .leakage_guard import (
        PAPER_ID_FIELDS,
        LeakageGuard,
        _iter_jsonl_stream,
        iter_jsonl,
        normalize_statement,
        statement_sha256,
    )
except ImportError:  # pragma: no cover - direct script execution
    from leakage_guard import (  # type: ignore[no-redef]
        PAPER_ID_FIELDS,
        LeakageGuard,
        _iter_jsonl_stream,
        iter_jsonl,
        normalize_statement,
        statement_sha256,
    )

logger = logging.getLogger(__name__)

_USER_TEMPLATE_PREFIX_RE = re.compile(
    r"^\s*Extract funding information from the following statement:\s*(?:\r?\n\r?\n|\r?\n|[ \t]+)",
    re.IGNORECASE,
)
_USER_TEMPLATE_EXACT_PREFIX = "Extract funding information from the following statement:\n\n"
_FORBIDDEN_ARXIV_BENCHMARK_SHARD = "shard-00000.parquet"
_DEFAULT_DISJOINT_ARXIV_SHARDS: tuple[str, ...] = ("shard-00002.parquet", "shard-00003.parquet")
_EVAL_BUNDLE_TRAIN_SPLIT_NAMES: frozenset[str] = frozenset(
    {
        "sft_train.jsonl",
        "sft_train.jsonl.gz",
        "rl_train.jsonl",
        "rl_train.jsonl.gz",
    }
)
_TOPUP_PRIORITY_LANGUAGES: frozenset[str] = frozenset({"ar", "el", "fa", "hi", "th"})
_LIGHT_LIGATURES: tuple[tuple[str, str], ...] = (
    ("ffi", "ﬃ"),
    ("ffl", "ﬄ"),
    ("ff", "ﬀ"),
    ("fi", "ﬁ"),
    ("fl", "ﬂ"),
)
_LOWERCASE_WORD_RE = re.compile(r"\b[^\W\d_]{7,}\b")
_ASCII_LOWER_WORD_RE = re.compile(r"\b[a-z]{4,}\b")

# Relative candidate paths inside mounted multilingual_mix dataset directory.
_MULTILINGUAL_MIX_SOURCES: tuple[tuple[str, tuple[str, ...], bool, bool], ...] = (
    ("multilingual", ("data/multilingual/train.jsonl", "data/multilingual/train.jsonl.gz"), False, False),
    ("openalex_gold", ("data/openalex_gold/train.jsonl", "data/openalex_gold/train.jsonl.gz"), False, False),
    (
        "degraded",
        ("train_degraded.jsonl", "train_degraded.jsonl.gz", "data/degraded/train.jsonl", "data/degraded/train.jsonl.gz"),
        False,
        True,
    ),
    (
        "with_context",
        (
            "data/with_context/train.jsonl",
            "data/with_context/train.jsonl.gz",
            "train_with_context.jsonl",
            "train_with_context.jsonl.gz",
        ),
        True,
        True,
    ),
    (
        "assignment_training",
        ("data/assignment_training/train.jsonl", "data/assignment_training/train.jsonl.gz"),
        False,
        False,
    ),
    (
        "assignment_swaps",
        ("data/assignment_swaps/train.jsonl", "data/assignment_swaps/train.jsonl.gz"),
        False,
        False,
    ),
    (
        "synthetic_degraded",
        ("data/degraded/synthetic.jsonl.gz", "data/degraded/synthetic.jsonl"),
        False,
        False,
    ),
    (
        "synthetic_with_context",
        ("data/with_context/synthetic.jsonl.gz", "data/with_context/synthetic.jsonl"),
        True,
        False,
    ),
    (
        "synthetic_bare",
        ("data/bare/synthetic.jsonl.gz", "data/bare/synthetic.jsonl"),
        False,
        False,
    ),
)


def unwrap_user_template(text: str) -> str:
    """Strip USER_TEMPLATE wrapper idempotently so prompts are never double-wrapped."""
    cleaned = text
    while True:
        if cleaned.startswith(_USER_TEMPLATE_EXACT_PREFIX):
            cleaned = cleaned[len(_USER_TEMPLATE_EXACT_PREFIX) :]
            continue
        match = _USER_TEMPLATE_PREFIX_RE.match(cleaned)
        if match is not None:
            cleaned = cleaned[match.end() :]
            continue
        break
    return cleaned


def _extract_user_message_or_prompt(record: Mapping[str, Any]) -> str | None:
    messages = record.get("messages")
    if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
        user_contents: list[str] = []
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            if msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    user_contents.append(content)
        if user_contents:
            return user_contents[-1]
    prompt = record.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt
    return None


def extract_statement_from_record(
    record: Mapping[str, Any],
    *,
    prefer_full_text: bool = False,
    prefer_messages: bool = False,
) -> str | None:
    """Extract raw funding statement text from direct fields, messages, or prompt wrappers."""
    raw: str | None = None

    if prefer_full_text:
        ft = record.get("full_text")
        if isinstance(ft, str) and ft.strip():
            raw = ft

    if raw is None and (prefer_full_text or prefer_messages):
        raw = _extract_user_message_or_prompt(record)

    if raw is None:
        for key in ("statement", "funding_statement", "full_text", "text", "candidate_text"):
            val = record.get(key)
            if isinstance(val, str) and val.strip():
                raw = val
                break

    if raw is None:
        raw = _extract_user_message_or_prompt(record)

    if raw is None:
        return None

    unwrapped = unwrap_user_template(raw)
    if not unwrapped.strip():
        return None
    return unwrapped


def _iter_expanded_records(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Expand records that bundle nested original/edited variants (e.g., assignment swaps)."""
    out: list[dict[str, Any]] = []
    if extract_statement_from_record(record) is not None:
        out.append(dict(record))
        return out

    base_meta = {k: record[k] for k in PAPER_ID_FIELDS if k in record}
    for nested_key in ("original", "edited"):
        nested = record.get(nested_key)
        if isinstance(nested, Mapping):
            merged = dict(base_meta)
            merged.update(nested)
            if extract_statement_from_record(merged) is not None:
                out.append(merged)
    return out


def _extract_assistant_content(record: Mapping[str, Any]) -> str | None:
    messages = record.get("messages")
    if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
        assistant_contents: list[str] = []
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            if msg.get("role") == "assistant":
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    assistant_contents.append(content)
        if assistant_contents:
            return strip_inkling_envelope(assistant_contents[-1]).strip()
    for key in ("assistant", "target", "output", "completion", "ct1_target", "teacher_json"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return strip_inkling_envelope(val).strip()
    return None


def _is_source_empty_negative(record: Mapping[str, Any]) -> bool:
    funders = record.get("funders")
    if isinstance(funders, list) and len(funders) == 0:
        return True
    reason = record.get("reason")
    if isinstance(reason, str) and reason.lower() in ("negative", "not_funding"):
        return True
    for field_name in ("source", "representation", "suite"):
        val = record.get(field_name)
        if isinstance(val, str) and "negative" in val.lower():
            return True
    assistant = _extract_assistant_content(record)
    if assistant == "[]":
        return True
    return False


def _has_multi_funder_awards(record: Mapping[str, Any]) -> bool:
    funders = record.get("funders")
    if not isinstance(funders, list):
        assistant = _extract_assistant_content(record)
        if assistant and assistant.startswith("[") and assistant != "[]":
            try:
                parsed = orjson.loads(assistant)
                if isinstance(parsed, list):
                    funders = parsed
            except Exception:
                funders = None
    if not isinstance(funders, list) or len(funders) < 2:
        return False
    for funder in funders:
        if not isinstance(funder, Mapping):
            continue
        awards = funder.get("awards")
        if isinstance(awards, list) and len(awards) > 0:
            for award in awards:
                if not isinstance(award, Mapping):
                    return True
                if (
                    award.get("award_ids")
                    or award.get("funding_scheme")
                    or award.get("award_title")
                ):
                    return True
    return False


def _categorize_eval_bundle_train_row(
    record: Mapping[str, Any],
    statement: str,
    language: str,
    is_empty: bool,
) -> str:
    rep = str(record.get("representation") or record.get("suite") or "").lower()
    src = str(record.get("source") or "").lower()
    row_key = str(record.get("row_key") or "").lower()
    is_non_en = language not in ("en", "english", "unknown", "")

    if is_empty:
        return "empty_negative"
    if (
        len(statement) >= 900
        or "with_context" in rep
        or "with_context" in src
        or "with_context" in row_key
        or "context" in rep
        or "context" in src
    ):
        return "with_context"
    if (
        "degraded" in rep
        or "degraded" in src
        or "degraded" in row_key
        or bool(record.get("augmentation"))
    ):
        return "degraded"
    if (
        "assignment" in src
        or "assignment" in rep
        or "ownership" in src
        or "ownership" in rep
        or _has_multi_funder_awards(record)
    ):
        return "assignment"
    if is_non_en:
        return "topup_non_en"
    if "openalex" in src:
        return "openalex_gold"
    return "sft_rl_train"


def _iter_eval_bundle_train_records(
    eval_bundle_or_dir: Path,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Stream splits/sft_train.jsonl(.gz) and splits/rl_train.jsonl(.gz) from an archive or directory."""
    if not eval_bundle_or_dir.exists():
        raise FileNotFoundError(f"Evaluation bundle or directory not found: {eval_bundle_or_dir}")

    if eval_bundle_or_dir.is_file():
        with tarfile.open(eval_bundle_or_dir, mode="r:*") as tf:
            all_train_members = [
                m
                for m in tf.getmembers()
                if m.isfile() and Path(m.name).name.lower() in _EVAL_BUNDLE_TRAIN_SPLIT_NAMES
            ]
            split_train_members = [
                m for m in all_train_members if "splits" in Path(m.name).parts
            ]
            members = sorted(
                split_train_members if split_train_members else all_train_members,
                key=lambda m: m.name,
            )
            for member in members:
                raw_fh = tf.extractfile(member)
                if raw_fh is None:
                    continue
                if member.name.lower().endswith(".gz"):
                    with gzip.GzipFile(fileobj=raw_fh, mode="rb") as gz_fh:
                        with io.TextIOWrapper(gz_fh, encoding="utf-8") as text_fh:
                            for rec in _iter_jsonl_stream(text_fh, source_label=member.name):
                                yield member.name, rec
                else:
                    with io.TextIOWrapper(raw_fh, encoding="utf-8") as text_fh:
                        for rec in _iter_jsonl_stream(text_fh, source_label=member.name):
                            yield member.name, rec
        return

    splits_root = eval_bundle_or_dir / "splits"
    search_dir = splits_root if splits_root.is_dir() else eval_bundle_or_dir
    files = sorted(
        p
        for p in search_dir.iterdir()
        if p.is_file() and p.name.lower() in _EVAL_BUNDLE_TRAIN_SPLIT_NAMES
    )
    for path in files:
        for rec in iter_jsonl(path):
            yield str(path), rec


def _load_eval_bundle_train_candidates(
    eval_bundle_or_dir: Path,
    guard: LeakageGuard,
    seen_norm: set[str],
    rejection_counts: Counter[str],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts_by_file: Counter[str] = Counter()
    for source_label, raw_rec in _iter_eval_bundle_train_records(eval_bundle_or_dir):
        for rec in _iter_expanded_records(raw_rec):
            rep_hint = str(rec.get("representation") or rec.get("suite") or rec.get("source") or "").lower()
            prefer_full = "context" in rep_hint
            stmt = extract_statement_from_record(rec, prefer_full_text=prefer_full)
            if stmt is None:
                rejection_counts["missing_statement"] += 1
                continue
            allowed, reason = guard.is_allowed(stmt, rec)
            if not allowed:
                rejection_counts[reason or "rejected"] += 1
                continue
            norm_key = normalize_statement(stmt)
            if norm_key in seen_norm:
                rejection_counts["duplicate_statement"] += 1
                continue
            seen_norm.add(norm_key)

            lang = _extract_language(rec)
            is_empty = _is_source_empty_negative(rec)
            stratum = _categorize_eval_bundle_train_row(rec, stmt, lang, is_empty)
            item = _make_pool_item(
                statement=stmt,
                source_bucket=stratum,
                language=lang,
                is_empty_hint=is_empty,
                record_meta=rec,
            )
            buckets[stratum].append(item)
            counts_by_file[source_label] += 1

    for src_label, cnt in sorted(counts_by_file.items()):
        logger.info("Loaded %d clean candidates from eval_bundle train split %s", cnt, src_label)
    return buckets, dict(sorted(counts_by_file.items()))


def _extract_language(record: Mapping[str, Any]) -> str:
    for key in ("statement_language", "language", "lang"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    return "unknown"


def canonicalize_gold_funders_to_ct1(funders: Any) -> tuple[str, str, int] | None:
    """Canonicalize verified gold funders (matching prepare.py:124-140) and verify CT1 bijection."""
    if not isinstance(funders, list):
        return None
    canon: list[dict[str, Any]] = []
    for funder in funders:
        if not isinstance(funder, Mapping):
            continue
        raw_awards = funder.get("awards") or []
        if isinstance(raw_awards, (str, bytes)) or not isinstance(raw_awards, Sequence):
            return None
        awards: list[dict[str, list[str]]] = []
        for aw in raw_awards:
            if not isinstance(aw, Mapping):
                continue
            raw_ids = aw.get("award_ids") or []
            raw_scheme = aw.get("funding_scheme") or []
            raw_title = aw.get("award_title") or []
            if any(
                isinstance(vals, (str, bytes)) or not isinstance(vals, Sequence)
                for vals in (raw_ids, raw_scheme, raw_title)
            ):
                return None
            awards.append(
                {
                    "award_ids": [str(x) for x in raw_ids if isinstance(x, str)],
                    "funding_scheme": [str(x) for x in raw_scheme if isinstance(x, str)],
                    "award_title": [str(x) for x in raw_title if isinstance(x, str)],
                }
            )
        canon.append({"funder_name": funder.get("funder_name"), "awards": awards})

    ct1_str, bij_err = encode_and_verify_ct1_bijection(canon)
    if bij_err is not None or ct1_str is None:
        return None
    return ct1_str, orjson.dumps(canon).decode("utf-8"), len(canon)


def _make_pool_item(
    *,
    statement: str,
    source_bucket: str,
    language: str,
    is_empty_hint: bool,
    record_meta: Mapping[str, Any],
    gold_funders: Any = None,
    clean_ref_statement: str | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "statement": statement,
        "source_bucket": source_bucket,
        "statement_language": language,
        "is_empty_hint": is_empty_hint,
        "stmt_sha256": statement_sha256(statement),
    }
    for key in PAPER_ID_FIELDS:
        if key in record_meta and record_meta[key] is not None:
            item[key] = record_meta[key]
    orig = record_meta.get("original")
    if isinstance(orig, str) and orig.strip():
        item["original"] = orig
    else:
        bare_fs = record_meta.get("funding_statement")
        if isinstance(bare_fs, str) and bare_fs.strip() and bare_fs != statement:
            item["original"] = bare_fs
    if gold_funders is not None:
        gold = canonicalize_gold_funders_to_ct1(gold_funders)
        if gold is not None:
            ct1_str, teacher_json, n_funders = gold
            item["gold_ct1_target"] = ct1_str
            item["gold_teacher_json"] = teacher_json
            item["gold_n_funders"] = n_funders
    if isinstance(clean_ref_statement, str) and clean_ref_statement.strip():
        item["clean_ref_statement"] = clean_ref_statement
        item["clean_ref_sha256"] = statement_sha256(clean_ref_statement)
    return item


def _is_already_degraded_record(rec: Mapping[str, Any], stmt: str, bucket_name: str) -> bool:
    if rec.get("augmentation"):
        return True
    rep = str(rec.get("representation") or "").lower()
    if "degraded" in rep:
        return True
    if bucket_name != "with_context":
        orig = rec.get("original")
        if isinstance(orig, str) and orig.strip() and normalize_statement(orig) != normalize_statement(stmt):
            return True
    return False


def _load_multilingual_mix_candidates(
    mix_dir: Path,
    guard: LeakageGuard,
    seen_norm: set[str],
    rejection_counts: Counter[str],
) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if not mix_dir.is_dir():
        raise FileNotFoundError(f"Multilingual mix directory not found: {mix_dir}")

    for bucket_name, rel_candidates, prefer_full_text, prefer_messages in _MULTILINGUAL_MIX_SOURCES:
        resolved_path: Path | None = None
        for rel in rel_candidates:
            cand = mix_dir / rel
            if cand.is_file():
                resolved_path = cand
                break
        if resolved_path is None:
            logger.warning(
                "Optional training source %s not found under %s (tried %s)",
                bucket_name,
                mix_dir,
                rel_candidates,
            )
            continue

        loaded_for_file = 0
        degraded_for_file = 0
        for raw_rec in iter_jsonl(resolved_path):
            for rec in _iter_expanded_records(raw_rec):
                stmt = extract_statement_from_record(
                    rec,
                    prefer_full_text=prefer_full_text,
                    prefer_messages=prefer_messages,
                )
                if stmt is None:
                    rejection_counts["missing_statement"] += 1
                    continue
                allowed, reason = guard.is_allowed(stmt, rec)
                if not allowed:
                    rejection_counts[reason or "rejected"] += 1
                    continue
                norm_key = normalize_statement(stmt)
                if norm_key in seen_norm:
                    rejection_counts["duplicate_statement"] += 1
                    continue
                seen_norm.add(norm_key)

                lang = _extract_language(rec)
                is_empty = _is_source_empty_negative(rec)
                funders = rec.get("funders")
                item = _make_pool_item(
                    statement=stmt,
                    source_bucket=bucket_name,
                    language=lang,
                    is_empty_hint=is_empty,
                    record_meta=rec,
                    gold_funders=funders if isinstance(funders, list) else None,
                )
                buckets[bucket_name].append(item)
                loaded_for_file += 1

                # Pair 4-tier v5 degradations with the clean gold target (matching prepare.py augment_openalex_balanced).
                if (
                    bucket_name in ("multilingual", "with_context")
                    and isinstance(funders, list)
                    and not _is_already_degraded_record(rec, stmt, bucket_name)
                ):
                    seed_int = int(statement_sha256(stmt)[:15], 16)
                    is_openalex = rec.get("source") in ("openalex_published_en", "openalex_non_english")
                    if is_openalex or (seed_int & 1) == 0:
                        deg_stmt = _degrade_with_v5_variants(stmt, seed_int, lang)
                        if deg_stmt != stmt:
                            deg_meta = dict(rec)
                            orig_val = rec.get("original")
                            if not isinstance(orig_val, str) or not orig_val.strip():
                                fs_val = rec.get("funding_statement")
                                orig_val = fs_val if isinstance(fs_val, str) and fs_val.strip() else stmt
                            deg_meta["original"] = orig_val

                            deg_allowed, deg_reason = guard.is_allowed(deg_stmt, deg_meta)
                            clean_allowed, clean_reason = guard.is_allowed(stmt, rec)
                            if not (deg_allowed and clean_allowed):
                                rejection_counts[(deg_reason or clean_reason) or "rejected"] += 1
                            else:
                                norm_deg = normalize_statement(deg_stmt)
                                if norm_deg not in seen_norm:
                                    seen_norm.add(norm_deg)
                                    deg_bucket = "degraded_openalex" if is_openalex else "degraded"
                                    buckets[deg_bucket].append(
                                        _make_pool_item(
                                            statement=deg_stmt,
                                            source_bucket=deg_bucket,
                                            language=lang,
                                            is_empty_hint=is_empty,
                                            record_meta=deg_meta,
                                            gold_funders=funders,
                                        )
                                    )
                                    degraded_for_file += 1
                                else:
                                    rejection_counts["duplicate_statement"] += 1
        logger.info(
            "Loaded %d clean candidates (+%d v5 degraded variants) from %s (%s)",
            loaded_for_file,
            degraded_for_file,
            bucket_name,
            resolved_path,
        )
    return buckets


def _iter_jsonl_fast(path: Path) -> Iterator[dict[str, Any]]:
    """Stream JSONL via binary line splitting and orjson so \\u2028/\\u2029 stay intact."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as fh:
        for line_no, raw_line in enumerate(fh, 1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = orjson.loads(stripped)
            except orjson.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if isinstance(obj, dict):
                yield obj


def _extract_context_paragraphs(raw_ctx: Any) -> list[str]:
    if not raw_ctx:
        return []
    items = raw_ctx if isinstance(raw_ctx, (list, tuple)) else [raw_ctx]
    paras: list[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if cleaned:
            paras.append(cleaned)
    return paras


def _trim_context_side(text: str, max_chars: int, *, keep: str) -> str:
    raw = text.strip()
    if len(raw) <= max_chars:
        return raw
    if keep == "tail":
        cut = raw[-max_chars:]
        match = re.search(r"\s+", cut)
        if match is not None and match.end() < max_chars // 4:
            return cut[match.end() :].strip()
        return cut.strip()
    cut = raw[:max_chars]
    idx = cut.rfind(" ")
    if idx > (max_chars * 3) // 4:
        return cut[:idx].strip()
    return cut.strip()


def _build_topup_context_text(
    bare_stmt: str,
    context_before: Any,
    context_after: Any,
    *,
    max_side_chars: int = 1400,
    max_total_chars: int = 3600,
) -> str | None:
    before_paras = _extract_context_paragraphs(context_before)[-2:]
    after_paras = _extract_context_paragraphs(context_after)[:2]
    if not before_paras and not after_paras:
        return None
    before_str = (
        _trim_context_side("\n\n".join(before_paras), max_side_chars, keep="tail")
        if before_paras
        else ""
    )
    after_str = (
        _trim_context_side("\n\n".join(after_paras), max_side_chars, keep="head")
        if after_paras
        else ""
    )
    full_text = "\n\n".join(p for p in (before_str, bare_stmt, after_str) if p)
    if full_text == bare_stmt or len(full_text) > max_total_chars:
        return None
    return full_text


def _make_light_degraded_statement(text: str, seed_int: int) -> str:
    """Apply deterministic light PDF/OCR/whitespace noise while preserving all digits and entity tokens."""
    local_rng = random.Random(seed_int)
    out = text

    # Hyphenate only all-lowercase long words so capitalized funder names and grant IDs stay intact.
    lower_words = [
        m.span()
        for m in _LOWERCASE_WORD_RE.finditer(out)
        if out[m.start() : m.end()].islower() and out[m.start() : m.end()].isalpha()
    ]
    if lower_words:
        k = min(len(lower_words), local_rng.choice((1, 2)))
        for start, end in sorted(local_rng.sample(lower_words, k), reverse=True):
            split_pos = local_rng.randint(start + 2, end - 2)
            out = out[:split_pos] + "-\n" + out[split_pos:]

    def _ligaturize(match: re.Match[str]) -> str:
        word = match.group(0)
        for seq, lig in _LIGHT_LIGATURES:
            if seq in word and local_rng.random() < 0.45:
                return word.replace(seq, lig, 1)
        return word

    out = _ASCII_LOWER_WORD_RE.sub(_ligaturize, out)

    safe_spaces = [
        i
        for i, ch in enumerate(out)
        if ch == " "
        and (i == 0 or not out[i - 1].isdigit())
        and (i + 1 >= len(out) or not out[i + 1].isdigit())
    ]
    if safe_spaces:
        n_ws = min(len(safe_spaces), local_rng.randint(1, 3))
        for pos in sorted(local_rng.sample(safe_spaces, n_ws), reverse=True):
            out = out[:pos] + local_rng.choice(("\u00a0", "  ", "\n")) + out[pos + 1 :]

    # Guarantee distinct normalized form for uncased/CJK scripts without mutating digits or entities.
    if normalize_statement(out) == normalize_statement(text):
        punct_positions = [i for i, ch in enumerate(out) if ch in ".,;，。；、"]
        if punct_positions and local_rng.random() < 0.5:
            pos = local_rng.choice(punct_positions)
            out = out[:pos] + "\u200b" + out[pos:]
        else:
            out = f"<p>{out}</p>"

    return out


@functools.lru_cache(maxsize=1)
def _load_make_variants_degrader() -> Callable[[str, int, str | None], str] | None:
    """Load make_variants.make_degraded from the v5 training tree when present on disk."""
    candidates: list[Path] = []
    parents = Path(__file__).resolve().parents
    if len(parents) > 3:
        candidates.append(
            parents[3]
            / "train"
            / "input-artifact-data-mix-grpo-mixed reward"
            / "inkling-2-mini-free"
            / "make_variants.py"
        )
    candidates.append(Path("/eval_stage/inkling-2-mini-free/make_variants.py"))

    target = next((cand for cand in candidates if cand.is_file()), None)
    if target is None:
        logger.warning(
            "make_variants.py not found on disk (checked %s); falling back to light degrader",
            [str(p) for p in candidates],
        )
        return None

    spec = importlib.util.spec_from_file_location("_v5_make_variants", target)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    make_degraded_fn = getattr(module, "make_degraded", None)
    if not callable(make_degraded_fn):
        return None

    def _degrade(text: str, seed: int, lang_hint: str | None) -> str:
        degraded_text, _aug = make_degraded_fn(text, seed, lang_hint)
        return str(degraded_text)

    logger.info("Loaded make_variants.make_degraded from %s", target)
    return _degrade


def _degrade_with_v5_variants(clean_text: str, seed_int: int, lang: str) -> str:
    lang_hint = lang if lang and lang not in ("unknown", "other", "und") else None
    degrader = _load_make_variants_degrader()
    if degrader is not None:
        return degrader(clean_text, seed_int % (2**31 - 1), lang_hint)
    return _make_light_degraded_statement(clean_text, seed_int)


def _load_topup_harvest_candidates(
    topup_harvest_dir: Path | None,
    guard: LeakageGuard,
    seen_norm: set[str],
    rejection_counts: Counter[str],
    rng: random.Random,
    *,
    max_bare_per_lang: int = 450,
    max_context_per_lang: int = 250,
    max_degraded_per_lang: int = 250,
) -> dict[str, list[dict[str, Any]]]:
    """Load verified gold/negative topup files and unverified U_* candidate shards from topup_harvest."""
    if topup_harvest_dir is None:
        return {}

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total_loaded = 0

    # 1. Verified gold OpenAlex files (matching prepare.py:1021-1024); LeakageGuard drops held-out test works.
    gold_sources = (
        (topup_harvest_dir / "final" / "gold_openalex_published_en.jsonl", "en"),
        (topup_harvest_dir / "final" / "gold_openalex_non_english.jsonl", "unknown"),
    )
    for gold_path, default_lang in gold_sources:
        if not gold_path.is_file():
            continue
        loaded_gold_file = 0
        for rec in _iter_jsonl_fast(gold_path):
            funders = rec.get("funders")
            if not isinstance(funders, list):
                continue
            bare_stmt = extract_statement_from_record(rec)
            if bare_stmt is None:
                rejection_counts["missing_statement"] += 1
                continue
            lang = _extract_language(rec)
            if lang == "unknown" and default_lang != "unknown":
                lang = default_lang

            rec_meta = dict(rec)
            orig = rec_meta.get("original")
            if not isinstance(orig, str) or not orig.strip():
                rec_meta["original"] = bare_stmt
            if rec_meta.get("work_id") is not None and not rec_meta.get("openalex_id"):
                rec_meta["openalex_id"] = rec_meta["work_id"]

            allowed, reason = guard.is_allowed(bare_stmt, rec_meta)
            if not allowed:
                rejection_counts[reason or "rejected"] += 1
                continue

            ctx_stmt = _build_topup_context_text(
                bare_stmt,
                rec.get("context_before"),
                rec.get("context_after"),
            )
            if ctx_stmt is not None:
                ctx_allowed, ctx_reason = guard.is_allowed(ctx_stmt, rec_meta)
                if not ctx_allowed:
                    rejection_counts[ctx_reason or "rejected"] += 1
                    continue

            is_empty = len(funders) == 0
            norm_bare = normalize_statement(bare_stmt)
            if norm_bare not in seen_norm:
                seen_norm.add(norm_bare)
                bare_bucket = (
                    "empty_negative"
                    if is_empty
                    else ("openalex_gold" if lang in ("en", "english") else "topup_non_en")
                )
                buckets[bare_bucket].append(
                    _make_pool_item(
                        statement=bare_stmt,
                        source_bucket=bare_bucket,
                        language=lang,
                        is_empty_hint=is_empty,
                        record_meta=rec_meta,
                        gold_funders=funders,
                    )
                )
                loaded_gold_file += 1
                total_loaded += 1
            else:
                rejection_counts["duplicate_statement"] += 1

            if ctx_stmt is not None:
                norm_ctx = normalize_statement(ctx_stmt)
                if norm_ctx not in seen_norm:
                    seen_norm.add(norm_ctx)
                    buckets["with_context"].append(
                        _make_pool_item(
                            statement=ctx_stmt,
                            source_bucket="with_context",
                            language=lang,
                            is_empty_hint=is_empty,
                            record_meta=rec_meta,
                            gold_funders=funders,
                        )
                    )
                    loaded_gold_file += 1
                    total_loaded += 1
                else:
                    rejection_counts["duplicate_statement"] += 1

            seed_int = int(statement_sha256(bare_stmt)[:15], 16)
            base_for_deg = ctx_stmt if (ctx_stmt is not None and (seed_int & 1) == 1) else bare_stmt
            deg_stmt = _degrade_with_v5_variants(base_for_deg, seed_int, lang)
            if deg_stmt != base_for_deg:
                deg_allowed, deg_reason = guard.is_allowed(deg_stmt, rec_meta)
                if deg_allowed:
                    norm_deg = normalize_statement(deg_stmt)
                    if norm_deg not in seen_norm:
                        seen_norm.add(norm_deg)
                        buckets["degraded"].append(
                            _make_pool_item(
                                statement=deg_stmt,
                                source_bucket="degraded",
                                language=lang,
                                is_empty_hint=is_empty,
                                record_meta=rec_meta,
                                gold_funders=funders,
                            )
                        )
                        loaded_gold_file += 1
                        total_loaded += 1
                    else:
                        rejection_counts["duplicate_statement"] += 1
                else:
                    rejection_counts[deg_reason or "rejected"] += 1
        logger.info("Loaded %d verified gold topup candidates from %s", loaded_gold_file, gold_path)

    # 2. Verified negative controls (clean + v5 degraded, matching prepare.py:520-560, 1024).
    neg_sources = (
        (
            topup_harvest_dir
            / "verification"
            / "review_status"
            / "astra"
            / "reviewed"
            / "rejected_openalex_published_en.jsonl",
            "en",
        ),
        (
            topup_harvest_dir
            / "verification"
            / "review_status"
            / "astra"
            / "reviewed"
            / "rejected_openalex_non_english.jsonl",
            "unknown",
        ),
        (
            topup_harvest_dir / "annotations" / "rejected_openalex_non_english.jsonl",
            "unknown",
        ),
    )
    for neg_path, default_lang in neg_sources:
        if not neg_path.is_file():
            continue
        loaded_neg_file = 0
        for rec in _iter_jsonl_fast(neg_path):
            if rec.get("reason") not in ("not_funding", "negative"):
                continue
            if rec.get("continues_in") is not None:
                continue
            raw_txt = rec.get("candidate_text") or rec.get("funding_statement") or rec.get("statement")
            if not isinstance(raw_txt, str):
                continue
            clean_stmt = unwrap_user_template(raw_txt).strip()
            if not clean_stmt:
                continue
            lang = _extract_language(rec)
            if lang == "unknown" and default_lang != "unknown":
                lang = default_lang

            rec_meta = dict(rec)
            rec_meta["original"] = clean_stmt
            if rec_meta.get("work_id") is not None and not rec_meta.get("openalex_id"):
                rec_meta["openalex_id"] = rec_meta["work_id"]

            allowed, reason = guard.is_allowed(clean_stmt, rec_meta)
            if not allowed:
                rejection_counts[reason or "rejected"] += 1
                continue

            norm_clean = normalize_statement(clean_stmt)
            if norm_clean not in seen_norm:
                seen_norm.add(norm_clean)
                buckets["empty_negative"].append(
                    _make_pool_item(
                        statement=clean_stmt,
                        source_bucket="empty_negative",
                        language=lang,
                        is_empty_hint=True,
                        record_meta=rec_meta,
                        gold_funders=[],
                    )
                )
                loaded_neg_file += 1
                total_loaded += 1
            else:
                rejection_counts["duplicate_statement"] += 1

            seed_int = int(statement_sha256(clean_stmt)[:15], 16)
            deg_stmt = _degrade_with_v5_variants(clean_stmt, seed_int, lang)
            if deg_stmt != clean_stmt:
                deg_allowed, deg_reason = guard.is_allowed(deg_stmt, rec_meta)
                if deg_allowed:
                    norm_deg = normalize_statement(deg_stmt)
                    if norm_deg not in seen_norm:
                        seen_norm.add(norm_deg)
                        buckets["empty_negative"].append(
                            _make_pool_item(
                                statement=deg_stmt,
                                source_bucket="empty_negative",
                                language=lang,
                                is_empty_hint=True,
                                record_meta=rec_meta,
                                gold_funders=[],
                            )
                        )
                        loaded_neg_file += 1
                        total_loaded += 1
                    else:
                        rejection_counts["duplicate_statement"] += 1
                else:
                    rejection_counts[deg_reason or "rejected"] += 1
        logger.info("Loaded %d verified negative candidates from %s", loaded_neg_file, neg_path)

    # 3. Unverified U_* candidate shards; degraded rows pair against clean bare_stmt via clean_ref_statement.
    candidates_root = topup_harvest_dir / "topup" / "candidates"
    if not candidates_root.is_dir():
        logger.info("Topup harvest candidates directory not found at %s; skipping shards", candidates_root)
        return buckets

    shard_paths = sorted(
        p
        for p in candidates_root.glob("U_*/shard-*.jsonl*")
        if p.is_file() and (p.name.endswith(".jsonl") or p.name.endswith(".jsonl.gz"))
    )
    if not shard_paths:
        logger.info("No topup harvest shard files found under %s; skipping shards", candidates_root)
        return buckets

    reservoir_cap = max(max_bare_per_lang, max_context_per_lang, max_degraded_per_lang) * 4
    clean_by_lang: dict[str, list[tuple[str, Any, Any, bool, dict[str, Any]]]] = defaultdict(list)
    seen_per_lang: Counter[str] = Counter()
    local_seen_bare: set[str] = set()

    for shard_path in shard_paths:
        folder_name = shard_path.parent.name
        folder_suffix = folder_name[2:].strip().lower() if folder_name.startswith("U_") else ""
        for rec in _iter_jsonl_fast(shard_path):
            candidate_text = rec.get("candidate_text")
            if not isinstance(candidate_text, str):
                rejection_counts["missing_statement"] += 1
                continue
            bare_stmt = unwrap_user_template(candidate_text).strip()
            if not (25 <= len(bare_stmt) <= 2800):
                continue

            lang = str(rec.get("statement_lang") or "").strip().lower()
            if not lang or lang in ("unknown", "und", "other", "remined"):
                if folder_suffix != "remined" and len(folder_suffix) == 2 and folder_suffix.isalpha():
                    lang = folder_suffix
                else:
                    lang = "unknown"

            rec_meta: dict[str, Any] = {"original": candidate_text}
            for key in PAPER_ID_FIELDS:
                if key in rec and rec[key] is not None:
                    rec_meta[key] = rec[key]
            work_id = rec.get("work_id")
            if work_id is not None:
                rec_meta["work_id"] = work_id
                if not rec_meta.get("openalex_id"):
                    rec_meta["openalex_id"] = work_id
            if rec.get("doi") is not None:
                rec_meta["doi"] = rec["doi"]

            allowed, reason = guard.is_allowed(bare_stmt, rec_meta)
            if not allowed:
                rejection_counts[reason or "rejected"] += 1
                continue

            norm_bare = normalize_statement(bare_stmt)
            if norm_bare in seen_norm or norm_bare in local_seen_bare:
                rejection_counts["duplicate_statement"] += 1
                continue
            local_seen_bare.add(norm_bare)

            entry = (
                bare_stmt,
                rec.get("context_before"),
                rec.get("context_after"),
                bool(rec.get("negative_declaration")),
                rec_meta,
            )
            seen_per_lang[lang] += 1
            buf = clean_by_lang[lang]
            if len(buf) < reservoir_cap:
                buf.append(entry)
            else:
                slot = rng.randrange(seen_per_lang[lang])
                if slot < reservoir_cap:
                    buf[slot] = entry

    shard_loaded = 0
    for lang in sorted(clean_by_lang):
        entries = clean_by_lang[lang]
        rng.shuffle(entries)
        bare_count = 0
        ctx_count = 0
        deg_count = 0

        for bare_stmt, ctx_before, ctx_after, is_neg, rec_meta in entries:
            if (
                bare_count >= max_bare_per_lang
                and ctx_count >= max_context_per_lang
                and deg_count >= max_degraded_per_lang
            ):
                break

            if bare_count < max_bare_per_lang:
                allowed, reason = guard.is_allowed(bare_stmt, rec_meta)
                if allowed:
                    norm_bare = normalize_statement(bare_stmt)
                    if norm_bare not in seen_norm:
                        seen_norm.add(norm_bare)
                        bare_bucket = "empty_negative" if is_neg else "topup_non_en"
                        buckets[bare_bucket].append(
                            _make_pool_item(
                                statement=bare_stmt,
                                source_bucket=bare_bucket,
                                language=lang,
                                is_empty_hint=is_neg,
                                record_meta=rec_meta,
                            )
                        )
                        bare_count += 1
                        shard_loaded += 1
                        total_loaded += 1
                    else:
                        rejection_counts["duplicate_statement"] += 1
                else:
                    rejection_counts[reason or "rejected"] += 1

            if ctx_count < max_context_per_lang:
                ctx_stmt = _build_topup_context_text(bare_stmt, ctx_before, ctx_after)
                if ctx_stmt is not None:
                    allowed, reason = guard.is_allowed(ctx_stmt, rec_meta)
                    if allowed:
                        norm_ctx = normalize_statement(ctx_stmt)
                        if norm_ctx not in seen_norm:
                            seen_norm.add(norm_ctx)
                            # Keep context labeled on ctx_stmt itself because neighbor paragraphs may contain funding info.
                            buckets["with_context"].append(
                                _make_pool_item(
                                    statement=ctx_stmt,
                                    source_bucket="with_context",
                                    language=lang,
                                    is_empty_hint=is_neg,
                                    record_meta=rec_meta,
                                )
                            )
                            ctx_count += 1
                            shard_loaded += 1
                            total_loaded += 1
                        else:
                            rejection_counts["duplicate_statement"] += 1
                    else:
                        rejection_counts[reason or "rejected"] += 1

            if deg_count < max_degraded_per_lang:
                seed_int = int(statement_sha256(str(rec_meta["original"]))[:15], 16)
                if (seed_int & 1) == 0:
                    deg_stmt = _degrade_with_v5_variants(bare_stmt, seed_int, lang)
                    if deg_stmt != bare_stmt:
                        allowed, reason = guard.is_allowed(deg_stmt, rec_meta)
                        if allowed:
                            norm_deg = normalize_statement(deg_stmt)
                            if norm_deg not in seen_norm:
                                seen_norm.add(norm_deg)
                                buckets["degraded"].append(
                                    _make_pool_item(
                                        statement=deg_stmt,
                                        source_bucket="degraded",
                                        language=lang,
                                        is_empty_hint=is_neg,
                                        record_meta=rec_meta,
                                        clean_ref_statement=bare_stmt,
                                    )
                                )
                                deg_count += 1
                                shard_loaded += 1
                                total_loaded += 1
                            else:
                                rejection_counts["duplicate_statement"] += 1
                        else:
                            rejection_counts[reason or "rejected"] += 1

    logger.info(
        "Loaded %d clean topup_harvest candidates (%d from U_* shards across %d languages) from %s",
        total_loaded,
        shard_loaded,
        len(clean_by_lang),
        topup_harvest_dir,
    )
    return buckets


def _load_reconstructed_assignment_candidates(
    multilingual_mix_dir: Path | None,
    upstream_grpo_dir: Path | None,
    guard: LeakageGuard,
    seen_norm: set[str],
    rejection_counts: Counter[str],
    *,
    rng: random.Random | None = None,
    max_upstream_multi_funder: int = 1500,
) -> list[dict[str, Any]]:
    """Reconstruct assignment edit sets and mine clean multi-funder ownership rows from upstream GRPO train."""
    if upstream_grpo_dir is None:
        return []
    upstream_path = upstream_grpo_dir / "data" / "full" / "train.jsonl"
    if not upstream_path.is_file():
        logger.info("Skipping upstream assignment candidates (missing %s)", upstream_path)
        return []

    sources = list(iter_jsonl(upstream_path))
    recovered_items: list[dict[str, Any]] = []

    resolve_tool = (
        multilingual_mix_dir / "tools" / "resolve_assignment_data.py"
        if multilingual_mix_dir is not None
        else None
    )
    if multilingual_mix_dir is not None and resolve_tool is not None and resolve_tool.is_file():
        with TemporaryDirectory() as work_dir_str:
            work_path = Path(work_dir_str)
            for kind, helper in (
                ("assignment_training", "resolve_assignment_data"),
                ("assignment_swaps", "reconstruct_assignment_swaps"),
            ):
                recipes_path = multilingual_mix_dir / "data" / kind / "train.jsonl"
                tool_path = multilingual_mix_dir / "tools" / f"{helper}.py"
                if not recipes_path.is_file() or not tool_path.is_file():
                    logger.warning(
                        "Skipping %s reconstruction (recipes=%s exists=%s, tool=%s exists=%s)",
                        kind,
                        recipes_path,
                        recipes_path.is_file(),
                        tool_path,
                        tool_path.is_file(),
                    )
                    continue

                output_path = work_path / f"{kind}.jsonl"
                cli_args = (
                    ["--output", str(output_path)]
                    if kind == "assignment_training"
                    else [str(output_path)]
                )
                try:
                    subprocess.run(
                        [
                            sys.executable,
                            str(tool_path),
                            str(recipes_path),
                            *cli_args,
                            "--source-file",
                            str(upstream_path),
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    recipe_rows = list(iter_jsonl(recipes_path))
                    recovered_rows = list(iter_jsonl(output_path))
                    if kind == "assignment_training":
                        pairs = [
                            (r["source"]["row_index"], recovered_rows[2 * i : 2 * i + 2])
                            for i, r in enumerate(recipe_rows)
                        ]
                    else:
                        pairs = [
                            (r["source_line"] - 1, [p["original"], p["edited"]])
                            for r, p in zip(recipe_rows, recovered_rows, strict=True)
                        ]
                except (subprocess.CalledProcessError, OSError, ValueError, KeyError, IndexError) as exc:
                    logger.warning("Failed to reconstruct %s via %s: %s", kind, tool_path, exc)
                    continue

                loaded_for_kind = 0
                for source_index, variants in pairs:
                    if not isinstance(source_index, int) or not (0 <= source_index < len(sources)):
                        continue
                    src = sources[source_index]
                    orig_stmt = src.get("original") or src.get("funding_statement")
                    for variant in variants:
                        if not isinstance(variant, Mapping):
                            continue
                        raw = dict(src)
                        if isinstance(orig_stmt, str) and orig_stmt.strip():
                            raw["original"] = orig_stmt
                        for key in ("funders", "funding_statement"):
                            if key in variant:
                                raw[key] = variant[key]
                        raw["source"] = kind
                        raw["statement_language"] = "en"

                        stmt = extract_statement_from_record(raw)
                        if stmt is None:
                            rejection_counts["missing_statement"] += 1
                            continue
                        allowed, reason = guard.is_allowed(stmt, raw)
                        if not allowed:
                            rejection_counts[reason or "rejected"] += 1
                            continue
                        norm_key = normalize_statement(stmt)
                        if norm_key in seen_norm:
                            rejection_counts["duplicate_statement"] += 1
                            continue
                        seen_norm.add(norm_key)

                        funders = raw.get("funders")
                        recovered_items.append(
                            _make_pool_item(
                                statement=stmt,
                                source_bucket="assignment",
                                language="en",
                                is_empty_hint=_is_source_empty_negative(raw),
                                record_meta=raw,
                                gold_funders=funders if isinstance(funders, list) else None,
                            )
                        )
                        loaded_for_kind += 1

                logger.info("Loaded %d clean reconstructed candidates from %s", loaded_for_kind, kind)

    # Mine direct clean multi-funder-with-awards rows from upstream GRPO train for award-ownership coverage.
    direct_indices = list(range(len(sources)))
    if rng is not None:
        rng.shuffle(direct_indices)
    direct_loaded = 0
    for idx in direct_indices:
        if direct_loaded >= max_upstream_multi_funder:
            break
        rec = sources[idx]
        funders = rec.get("funders")
        if not isinstance(funders, list) or not _has_multi_funder_awards(rec):
            continue
        stmt = extract_statement_from_record(rec)
        if stmt is None:
            rejection_counts["missing_statement"] += 1
            continue
        allowed, reason = guard.is_allowed(stmt, rec)
        if not allowed:
            rejection_counts[reason or "rejected"] += 1
            continue
        norm_key = normalize_statement(stmt)
        if norm_key in seen_norm:
            rejection_counts["duplicate_statement"] += 1
            continue
        seen_norm.add(norm_key)
        lang = _extract_language(rec)
        if lang == "unknown":
            lang = "en"
        recovered_items.append(
            _make_pool_item(
                statement=stmt,
                source_bucket="assignment",
                language=lang,
                is_empty_hint=_is_source_empty_negative(rec),
                record_meta=rec,
                gold_funders=funders,
            )
        )
        direct_loaded += 1

    if direct_loaded:
        logger.info("Loaded %d clean multi-funder ownership candidates directly from %s", direct_loaded, upstream_path)

    return recovered_items


def _load_disjoint_arxiv_candidates(
    arxiv_parquet_dir: Path,
    guard: LeakageGuard,
    seen_norm: set[str],
    rejection_counts: Counter[str],
    *,
    shard_names: Sequence[str] = _DEFAULT_DISJOINT_ARXIV_SHARDS,
    max_candidates: int = 8000,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    if not arxiv_parquet_dir.is_dir():
        raise FileNotFoundError(f"ArXiv parquet directory not found: {arxiv_parquet_dir}")

    for shard_name in shard_names:
        if Path(shard_name).name == _FORBIDDEN_ARXIV_BENCHMARK_SHARD:
            raise ValueError(
                f"Refusing to read benchmark shard {_FORBIDDEN_ARXIV_BENCHMARK_SHARD!r} for training!"
            )
        shard_path = arxiv_parquet_dir / shard_name
        if not shard_path.is_file():
            logger.warning("Disjoint ArXiv shard not found: %s", shard_path)
            continue

        pf = pq.ParquetFile(shard_path)
        wanted = set(PAPER_ID_FIELDS) | {"predicted_statements", "funding_statement", "statement", "text"}
        present = [c for c in pf.schema_arrow.names if c in wanted]
        for batch in pf.iter_batches(batch_size=2048, columns=present or None):
            for row in batch.to_pylist():
                stmts: list[str] = []
                ps = row.get("predicted_statements")
                if isinstance(ps, (list, tuple)):
                    stmts.extend(s for s in ps if isinstance(s, str) and s.strip())
                else:
                    scalar = extract_statement_from_record(row)
                    if scalar is not None:
                        stmts.append(scalar)
                for raw_stmt in stmts:
                    stmt = unwrap_user_template(raw_stmt)
                    if not stmt.strip():
                        continue
                    allowed, reason = guard.is_allowed(stmt, row)
                    if not allowed:
                        rejection_counts[reason or "rejected"] += 1
                        continue
                    norm_key = normalize_statement(stmt)
                    if norm_key in seen_norm:
                        rejection_counts["duplicate_statement"] += 1
                        continue
                    seen_norm.add(norm_key)
                    candidates.append(
                        _make_pool_item(
                            statement=stmt,
                            source_bucket="arxiv_prod",
                            language="en",
                            is_empty_hint=False,
                            record_meta=row,
                        )
                    )
                    if len(candidates) >= max_candidates:
                        return candidates
    return candidates


def _round_robin_by_language(
    items: Sequence[dict[str, Any]],
    limit: int,
    rng: random.Random,
    *,
    prefer_gold: bool = False,
) -> list[dict[str, Any]]:
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_lang[str(item.get("statement_language", "unknown"))].append(item)
    for lang in sorted(by_lang):
        lang_items = by_lang[lang]
        rng.shuffle(lang_items)
        if prefer_gold:
            by_lang[lang] = [x for x in lang_items if "gold_ct1_target" in x] + [
                x for x in lang_items if "gold_ct1_target" not in x
            ]

    selected: list[dict[str, Any]] = []
    langs = sorted(by_lang.keys())
    idx_by_lang = {lang: 0 for lang in langs}
    while len(selected) < limit:
        progressed = False
        for lang in langs:
            pos = idx_by_lang[lang]
            lang_items = by_lang[lang]
            if pos < len(lang_items):
                selected.append(lang_items[pos])
                idx_by_lang[lang] = pos + 1
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
    return selected


def _interleave_buckets_by_language(
    bucket_lists: Sequence[Sequence[dict[str, Any]]],
    limit: int,
    rng: random.Random,
    *,
    prefer_gold: bool = False,
) -> list[dict[str, Any]]:
    ordered_buckets = [
        _round_robin_by_language(bucket, len(bucket), rng, prefer_gold=prefer_gold)
        for bucket in bucket_lists
        if bucket
    ]
    if not ordered_buckets or limit <= 0:
        return []
    selected: list[dict[str, Any]] = []
    positions = [0] * len(ordered_buckets)
    while len(selected) < limit:
        progressed = False
        for idx, bucket in enumerate(ordered_buckets):
            pos = positions[idx]
            if pos < len(bucket):
                selected.append(bucket[pos])
                positions[idx] = pos + 1
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
    return selected


def curate_disjoint_pool(
    *,
    guard: LeakageGuard,
    multilingual_mix_dir: Path | None = None,
    arxiv_parquet_dir: Path | None = None,
    eval_bundle: Path | None = None,
    topup_harvest_dir: Path | None = None,
    upstream_grpo_dir: Path | None = None,
    max_samples: int = 22000,
    arxiv_target: int = 3000,
    arxiv_shards: Sequence[str] = _DEFAULT_DISJOINT_ARXIV_SHARDS,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build a balanced, deduplicated, LeakageGuard-verified 24-language + 9-suite statement pool."""
    if max_samples <= 0:
        raise ValueError("max_samples must be positive")

    rng = random.Random(seed)
    seen_norm: set[str] = set()
    rejection_counts: Counter[str] = Counter()
    all_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    eval_bundle_train_counts: dict[str, int] = {}
    topup_harvest_counts: dict[str, int] = {}
    reconstructed_assignment_count = 0

    if eval_bundle is not None:
        eb_buckets, eval_bundle_train_counts = _load_eval_bundle_train_candidates(
            eval_bundle,
            guard,
            seen_norm,
            rejection_counts,
        )
        for name, items in eb_buckets.items():
            all_buckets[name].extend(items)

    if multilingual_mix_dir is not None:
        mix_buckets = _load_multilingual_mix_candidates(
            multilingual_mix_dir,
            guard,
            seen_norm,
            rejection_counts,
        )
        for name, items in mix_buckets.items():
            all_buckets[name].extend(items)

    if upstream_grpo_dir is not None:
        reconstructed_assignment = _load_reconstructed_assignment_candidates(
            multilingual_mix_dir,
            upstream_grpo_dir,
            guard,
            seen_norm,
            rejection_counts,
            rng=rng,
        )
        reconstructed_assignment_count = len(reconstructed_assignment)
        if reconstructed_assignment:
            all_buckets["assignment"].extend(reconstructed_assignment)

    if topup_harvest_dir is not None:
        topup_buckets = _load_topup_harvest_candidates(
            topup_harvest_dir,
            guard,
            seen_norm,
            rejection_counts,
            rng,
        )
        topup_harvest_counts = {name: len(items) for name, items in sorted(topup_buckets.items())}
        for name, items in topup_buckets.items():
            all_buckets[name].extend(items)

    arxiv_candidates: list[dict[str, Any]] = []
    if arxiv_parquet_dir is not None and arxiv_target > 0:
        arxiv_candidates = _load_disjoint_arxiv_candidates(
            arxiv_parquet_dir,
            guard,
            seen_norm,
            rejection_counts,
            shard_names=arxiv_shards,
            max_candidates=max(arxiv_target * 2, 6000),
        )

    all_non_arxiv_items: list[dict[str, Any]] = []
    for name in sorted(all_buckets):
        all_non_arxiv_items.extend(all_buckets[name])

    picked_ids: set[str] = set()
    selected: list[dict[str, Any]] = []

    def _take(items: Sequence[dict[str, Any]], quota: int) -> int:
        taken = 0
        for item in items:
            if taken >= quota or len(selected) >= max_samples:
                break
            sha = item["stmt_sha256"]
            if sha in picked_ids:
                continue
            picked_ids.add(sha)
            selected.append(item)
            taken += 1
        return taken

    # 1. Clean multilingual + openalex_gold (up to 28%), balanced across languages including English.
    clean_core_items = list(all_buckets.get("multilingual", ())) + list(all_buckets.get("openalex_gold", ()))
    if clean_core_items:
        core_quota = max(1, int(round(max_samples * 0.28)))
        _take(
            _round_robin_by_language(clean_core_items, len(clean_core_items), rng, prefer_gold=True),
            core_quota,
        )

    # 2. 4-tier v5 degraded coverage (up to 22%), round-robin across degraded_openalex/degraded and languages.
    deg_oa_items = list(all_buckets.get("degraded_openalex", ()))
    deg_items = list(all_buckets.get("degraded", ()))
    if deg_oa_items or deg_items:
        deg_quota = max(1, int(round(max_samples * 0.22)))
        _take(
            _interleave_buckets_by_language(
                (deg_oa_items, deg_items),
                len(deg_oa_items) + len(deg_items),
                rng,
                prefer_gold=True,
            ),
            deg_quota,
        )

    # 3. With-context coverage (up to 14%), balanced across languages.
    ctx_items = list(all_buckets.get("with_context", ()))
    if ctx_items:
        ctx_quota = max(1, int(round(max_samples * 0.14)))
        _take(
            _round_robin_by_language(ctx_items, len(ctx_items), rng, prefer_gold=True),
            ctx_quota,
        )

    # 4. Award-ownership / multi-funder assignment rows (up to 8%).
    assignment_explicit = list(all_buckets.get("assignment_training", ())) + list(
        all_buckets.get("assignment_swaps", ())
    )
    assignment_rest = list(all_buckets.get("assignment", ()))
    rng.shuffle(assignment_explicit)
    # Keep reconstructed swap/edit pairs (leading items in assignment_rest) ahead of general multi-funder rows.
    assignment_ordered = assignment_explicit + assignment_rest
    if assignment_ordered:
        _take(assignment_ordered, max(1, int(round(max_samples * 0.08))))

    # 5. Empty-negative examples (clean + degraded verified negatives): max(600, 5%) at full scale.
    empty_items = [
        item
        for item in all_non_arxiv_items
        if item["is_empty_hint"] or item["source_bucket"] == "empty_negative"
    ]
    already_empty = sum(1 for r in selected if r["is_empty_hint"] or r["source_bucket"] == "empty_negative")
    target_empty = (
        max(600, int(round(max_samples * 0.05)))
        if max_samples >= 10000
        else max(1, int(round(max_samples * 0.05)))
    )
    need_empty = max(0, target_empty - already_empty)
    if need_empty > 0 and empty_items:
        _take(
            _round_robin_by_language(empty_items, len(empty_items), rng, prefer_gold=True),
            need_empty,
        )

    # 6. 24-language bare topup (up to 12%), round-robin across non-English languages.
    topup_items = list(all_buckets.get("topup_non_en", ()))
    if topup_items:
        topup_quota = max(1, int(round(max_samples * 0.12)))
        topup_non_en = [
            item
            for item in topup_items
            if item["statement_language"] not in ("en", "english", "unknown", "")
        ]
        taken_topup = _take(
            _round_robin_by_language(topup_non_en, len(topup_non_en), rng, prefer_gold=True),
            topup_quota,
        )
        if taken_topup < topup_quota:
            topup_rem = [item for item in topup_items if item["stmt_sha256"] not in picked_ids]
            _take(
                _round_robin_by_language(topup_rem, len(topup_rem), rng, prefer_gold=True),
                topup_quota - taken_topup,
            )

    # 7. Synthetic calibration suites (up to 5%), interleaved across degraded/with_context/bare.
    synth_buckets = [
        list(all_buckets.get(name, ()))
        for name in ("synthetic_degraded", "synthetic_with_context", "synthetic_bare")
    ]
    total_synth = sum(len(b) for b in synth_buckets)
    if total_synth > 0:
        synth_quota = max(1, int(round(max_samples * 0.05)))
        _take(
            _interleave_buckets_by_language(synth_buckets, total_synth, rng, prefer_gold=True),
            synth_quota,
        )

    # 8. Disjoint production ArXiv statements (shard-00002 / shard-00003), capped at 8%.
    if arxiv_candidates and arxiv_target > 0:
        eff_arxiv_quota = min(arxiv_target, max(1, int(round(max_samples * 0.08))))
        rng.shuffle(arxiv_candidates)
        _take(arxiv_candidates, eff_arxiv_quota)

    # 9. Top up any remaining budget from leftover non-ArXiv (real before synthetic), then leftover ArXiv.
    if len(selected) < max_samples:
        leftover_real = [
            item
            for item in all_non_arxiv_items
            if item["stmt_sha256"] not in picked_ids and not item["source_bucket"].startswith("synthetic_")
        ]
        rng.shuffle(leftover_real)
        _take(leftover_real, max_samples - len(selected))
    if len(selected) < max_samples:
        leftover_synth = [
            item
            for item in all_non_arxiv_items
            if item["stmt_sha256"] not in picked_ids and item["source_bucket"].startswith("synthetic_")
        ]
        rng.shuffle(leftover_synth)
        _take(leftover_synth, max_samples - len(selected))
    if len(selected) < max_samples:
        leftover_arxiv = [item for item in arxiv_candidates if item["stmt_sha256"] not in picked_ids]
        rng.shuffle(leftover_arxiv)
        _take(leftover_arxiv, max_samples - len(selected))

    rng.shuffle(selected)

    # Hard zero-leakage assertion on the final selected pool.
    clean_audit = guard.assert_dataset_clean(selected)

    report = {
        "max_samples_requested": max_samples,
        "selected_count": len(selected),
        "degrader_backend": "make_variants_v5" if _load_make_variants_degrader() is not None else "light_fallback",
        "eval_bundle_train_loaded": eval_bundle_train_counts,
        "topup_harvest_loaded": topup_harvest_counts,
        "reconstructed_assignment_loaded": reconstructed_assignment_count,
        "gold_target_count": sum(1 for r in selected if "gold_ct1_target" in r),
        "clean_ref_count": sum(1 for r in selected if "clean_ref_statement" in r),
        "by_source_bucket": dict(sorted(Counter(r["source_bucket"] for r in selected).items())),
        "by_language": dict(sorted(Counter(r["statement_language"] for r in selected).items())),
        "distinct_languages": len({r["statement_language"] for r in selected}),
        "empty_hint_count": sum(1 for r in selected if r["is_empty_hint"]),
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "leakage_audit": clean_audit,
        "guard_summary": guard.summary(),
    }
    return selected, report


def encode_and_verify_ct1_bijection(
    funders_dicts: Sequence[Mapping[str, Any]],
) -> tuple[str | None, str | None]:
    """Encode canonical funder dicts to CT1 and verify lossless round-trip bijection."""
    try:
        ct1_str = CompactTupleV1Codec.encode(funders_dicts)
        decoded_dicts = CompactTupleV1Codec.decode_to_dicts(ct1_str)
        decoded_canonical_json = CompactTupleV1Codec.decode_to_canonical_json(ct1_str)
        expected_canonical_bytes = orjson.dumps(list(funders_dicts))
    except Exception as exc:
        return None, f"CT1CodecError: {exc}"

    if decoded_dicts != list(funders_dicts):
        return None, "BijectionMismatch: decoded_dicts != original funders_dicts"
    if orjson.loads(decoded_canonical_json) != orjson.loads(expected_canonical_bytes):
        return None, "BijectionMismatch: parsed canonical JSON mismatch"
    if decoded_canonical_json.encode("utf-8") != expected_canonical_bytes:
        return None, "BijectionMismatch: canonical JSON byte representation mismatch"
    return ct1_str, None


def build_teacher_ct1_records(
    pool_records: Sequence[Mapping[str, Any]],
    parsed_statements: Sequence[ParsedStatement],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter teacher predictions to error-free, stop-completed, bijective CT1 training records."""
    if len(pool_records) != len(parsed_statements):
        raise ValueError(
            f"Length mismatch: {len(pool_records)} pool records vs {len(parsed_statements)} parsed outputs"
        )

    kept: list[dict[str, Any]] = []
    dropped_error = 0
    dropped_non_stop = 0
    dropped_bijection = 0
    empty_targets = 0
    nonempty_targets = 0
    total_teacher_json_chars = 0
    total_ct1_chars = 0
    total_teacher_completion_tokens = 0

    for rec, parsed in zip(pool_records, parsed_statements, strict=True):
        if parsed.error is not None or parsed.funders_dicts is None:
            dropped_error += 1
            continue
        if parsed.stop_reason != "stop":
            dropped_non_stop += 1
            continue

        ct1_str, bij_err = encode_and_verify_ct1_bijection(parsed.funders_dicts)
        if bij_err is not None or ct1_str is None:
            dropped_bijection += 1
            continue

        teacher_json = orjson.dumps(parsed.funders_dicts).decode("utf-8")
        if len(parsed.funders_dicts) == 0:
            empty_targets += 1
        else:
            nonempty_targets += 1

        total_teacher_json_chars += len(teacher_json)
        total_ct1_chars += len(ct1_str)
        total_teacher_completion_tokens += parsed.completion_tokens

        kept_row: dict[str, Any] = {
            "statement": rec["statement"],
            "ct1_target": ct1_str,
            "teacher_json": teacher_json,
            "source_bucket": rec.get("source_bucket", "unknown"),
            "statement_language": rec.get("statement_language", "unknown"),
            "teacher_prompt_tokens": parsed.prompt_tokens,
            "teacher_completion_tokens": parsed.completion_tokens,
            "n_funders": len(parsed.funders_dicts),
        }
        # Preserve paper keys for downstream verification/auditing.
        for key in PAPER_ID_FIELDS:
            if key in rec and rec[key] is not None:
                kept_row[key] = rec[key]
        if isinstance(rec.get("original"), str):
            kept_row["original"] = rec["original"]
        kept.append(kept_row)

    n_kept = len(kept)
    stats: dict[str, Any] = {
        "total_in": len(pool_records),
        "kept": n_kept,
        "dropped_teacher_error": dropped_error,
        "dropped_non_stop": dropped_non_stop,
        "dropped_bijection_mismatch": dropped_bijection,
        "empty_targets": empty_targets,
        "nonempty_targets": nonempty_targets,
        "bijection_verified_rate": 1.0 if n_kept > 0 else 0.0,
        "mean_teacher_json_chars": (total_teacher_json_chars / n_kept) if n_kept else 0.0,
        "mean_ct1_chars": (total_ct1_chars / n_kept) if n_kept else 0.0,
        "char_compression_ratio": (
            (total_teacher_json_chars / total_ct1_chars) if total_ct1_chars > 0 else 0.0
        ),
        "mean_teacher_completion_tokens": (
            (total_teacher_completion_tokens / n_kept) if n_kept else 0.0
        ),
    }
    return kept, stats


def split_train_val(
    records: Sequence[dict[str, Any]],
    *,
    val_fraction: float = 0.05,
    max_val: int = 500,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified deterministic train/val split by (source_bucket, statement_language)."""
    if not records:
        return [], []
    if len(records) == 1:
        return list(records), []

    rng = random.Random(seed)
    target_val = min(max_val, max(1, int(round(len(records) * val_fraction))))
    by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        stratum = (
            str(rec.get("source_bucket", "unknown")),
            str(rec.get("statement_language", "unknown")),
        )
        by_stratum[stratum].append(rec)

    train_out: list[dict[str, Any]] = []
    val_out: list[dict[str, Any]] = []

    for stratum in sorted(by_stratum):
        group = list(by_stratum[stratum])
        rng.shuffle(group)
        if len(group) >= 4:
            n_val = max(1, int(round(len(group) * val_fraction)))
            n_val = min(n_val, len(group) - 1)
            val_out.extend(group[:n_val])
            train_out.extend(group[n_val:])
        else:
            train_out.extend(group)

    # Cap or top up val_out to stay near target_val.
    rng.shuffle(val_out)
    if len(val_out) > target_val:
        train_out.extend(val_out[target_val:])
        val_out = val_out[:target_val]
    elif len(val_out) < target_val and len(train_out) > 1:
        rng.shuffle(train_out)
        need = min(target_val - len(val_out), len(train_out) - 1)
        val_out.extend(train_out[:need])
        train_out = train_out[need:]

    rng.shuffle(train_out)
    rng.shuffle(val_out)
    return train_out, val_out


def write_jsonl_atomic(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(dict(rec), ensure_ascii=False, separators=(",", ":")) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _release_gpu_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except ImportError:
        pass


def _load_clean_teacher_cache(
    cache_dir: Path,
    guard: LeakageGuard | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Load clean, LeakageGuard-checked, bijective CT1 rows from an existing teacher cache dir."""
    cached_by_sha: dict[str, dict[str, Any]] = {}
    stats = {
        "loaded_valid": 0,
        "rejected_malformed": 0,
        "rejected_leakage": 0,
        "rejected_bijection": 0,
        "duplicates_skipped": 0,
    }
    if not cache_dir.is_dir():
        return cached_by_sha, stats

    for fname in ("ct1_train.jsonl", "ct1_val.jsonl"):
        fpath = cache_dir / fname
        if not fpath.is_file():
            continue
        for row in iter_jsonl(fpath):
            stmt = row.get("statement")
            ct1_target = row.get("ct1_target")
            if not isinstance(stmt, str) or not stmt.strip() or not isinstance(ct1_target, str) or not ct1_target:
                stats["rejected_malformed"] += 1
                continue
            if guard is not None:
                allowed, _ = guard.is_allowed(stmt, row)
                if not allowed:
                    stats["rejected_leakage"] += 1
                    continue
            try:
                decoded = CompactTupleV1Codec.decode_to_dicts(ct1_target)
                re_encoded, bij_err = encode_and_verify_ct1_bijection(decoded)
            except Exception:
                decoded = []
                re_encoded, bij_err = None, "decode_error"
            if bij_err is not None or re_encoded != ct1_target:
                stats["rejected_bijection"] += 1
                continue

            sha = statement_sha256(stmt)
            if sha in cached_by_sha:
                stats["duplicates_skipped"] += 1
                continue

            canonical_json = orjson.dumps(decoded).decode("utf-8")
            clean_row = dict(row)
            clean_row["statement"] = stmt
            clean_row["ct1_target"] = ct1_target
            clean_row["teacher_json"] = canonical_json
            clean_row["n_funders"] = len(decoded)
            cached_by_sha[sha] = clean_row
            stats["loaded_valid"] += 1

    return cached_by_sha, stats


def _build_labeled_row_from_target(
    rec: Mapping[str, Any],
    *,
    ct1_target: str,
    teacher_json: str,
    n_funders: int,
    teacher_prompt_tokens: int = 0,
    teacher_completion_tokens: int = 0,
    clean_ref_sha256: str | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "statement": str(rec["statement"]),
        "ct1_target": ct1_target,
        "teacher_json": teacher_json,
        "source_bucket": rec.get("source_bucket", "unknown"),
        "statement_language": rec.get("statement_language", "unknown"),
        "teacher_prompt_tokens": int(teacher_prompt_tokens),
        "teacher_completion_tokens": int(teacher_completion_tokens),
        "n_funders": int(n_funders),
    }
    if clean_ref_sha256:
        row["clean_ref_sha256"] = clean_ref_sha256
    for key in PAPER_ID_FIELDS:
        if key in rec and rec[key] is not None:
            row[key] = rec[key]
    if isinstance(rec.get("original"), str):
        row["original"] = rec["original"]
    return row


def run_v5_teacher_labeling(
    *,
    pool_records: Sequence[Mapping[str, Any]],
    v5_vllm_dir: Path,
    work_dir: Path,
    guard: LeakageGuard | None = None,
    val_fraction: float = 0.05,
    max_val: int = 500,
    seed: int = 42,
    reuse_teacher_cache_dir: Path | None = None,
    backend_override: InferenceBackend | None = None,
    token_encoder_override: TokenPromptEncoder | None = None,
) -> dict[str, Any]:
    """Resolve verified gold targets, clean-ref pairings, and delta v5-teacher CT1 labels."""
    work_dir.mkdir(parents=True, exist_ok=True)
    profile = get_profile("inkling-2-mini")

    cached_by_sha: dict[str, dict[str, Any]] = {}
    cache_stats = {
        "loaded_valid": 0,
        "rejected_malformed": 0,
        "rejected_leakage": 0,
        "rejected_bijection": 0,
        "duplicates_skipped": 0,
    }
    if reuse_teacher_cache_dir is not None and reuse_teacher_cache_dir.is_dir():
        cached_by_sha, cache_stats = _load_clean_teacher_cache(reuse_teacher_cache_dir, guard)
        logger.info(
            "Loaded %d clean bijective teacher-cached rows from %s (rejected: leakage=%d, bijection=%d)",
            cache_stats["loaded_valid"],
            reuse_teacher_cache_dir,
            cache_stats["rejected_leakage"],
            cache_stats["rejected_bijection"],
        )

    deduped_pool: list[tuple[str, Mapping[str, Any]]] = []
    seen_shas: set[str] = set()
    for rec in pool_records:
        stmt = str(rec["statement"])
        sha = statement_sha256(stmt)
        if sha in seen_shas:
            continue
        seen_shas.add(sha)
        deduped_pool.append((sha, rec))

    gold_direct_hits: list[dict[str, Any]] = []
    gold_by_sha: dict[str, dict[str, Any]] = {}
    non_gold_pool: list[tuple[str, Mapping[str, Any]]] = []

    # Pass 1: Resolve verified bijective gold_ct1_target rows with 0 teacher inference.
    for sha, rec in deduped_pool:
        raw_gold_ct1 = rec.get("gold_ct1_target")
        if isinstance(raw_gold_ct1, str) and raw_gold_ct1:
            gold_json = rec.get("gold_teacher_json")
            gold_n = rec.get("gold_n_funders")
            if not isinstance(gold_json, str) or not isinstance(gold_n, int):
                try:
                    decoded = CompactTupleV1Codec.decode_to_dicts(raw_gold_ct1)
                    re_encoded, bij_err = encode_and_verify_ct1_bijection(decoded)
                except Exception:
                    decoded = []
                    re_encoded, bij_err = None, "decode_error"
                if bij_err is not None or re_encoded != raw_gold_ct1:
                    non_gold_pool.append((sha, rec))
                    continue
                gold_json = orjson.dumps(decoded).decode("utf-8")
                gold_n = len(decoded)

            gold_row = _build_labeled_row_from_target(
                rec,
                ct1_target=raw_gold_ct1,
                teacher_json=gold_json,
                n_funders=gold_n,
            )
            if guard is not None:
                allowed, _ = guard.is_allowed(gold_row["statement"], gold_row)
                if not allowed:
                    continue
            gold_direct_hits.append(gold_row)
            gold_by_sha[sha] = gold_row
        else:
            non_gold_pool.append((sha, rec))

    # Pass 2: Resolve clean_ref_statement pairings and direct cache hits; collect deduplicated teacher batch.
    cached_hits: list[dict[str, Any]] = []
    clean_ref_resolved_count = 0
    teacher_targets_by_sha: dict[str, str] = {}
    pending_teacher_recs: list[tuple[Mapping[str, Any], str, bool]] = []

    for sha, rec in non_gold_pool:
        stmt = str(rec["statement"])
        clean_ref_stmt = rec.get("clean_ref_statement")
        if isinstance(clean_ref_stmt, str) and clean_ref_stmt.strip():
            if guard is not None:
                stmt_ok, _ = guard.is_allowed(stmt, rec)
                ref_ok, _ = guard.is_allowed(clean_ref_stmt, rec)
                if not (stmt_ok and ref_ok):
                    continue
            ref_sha = str(rec.get("clean_ref_sha256") or statement_sha256(clean_ref_stmt))
            gold_ref = gold_by_sha.get(ref_sha)
            if gold_ref is not None:
                gold_direct_hits.append(
                    _build_labeled_row_from_target(
                        rec,
                        ct1_target=gold_ref["ct1_target"],
                        teacher_json=gold_ref["teacher_json"],
                        n_funders=gold_ref["n_funders"],
                        clean_ref_sha256=ref_sha,
                    )
                )
                clean_ref_resolved_count += 1
                continue
            cached_ref = cached_by_sha.get(ref_sha)
            if cached_ref is None:
                # Only reuse a degraded row's own cache entry if it was already clean-ref labeled.
                cached_self = cached_by_sha.get(sha)
                if cached_self is not None and cached_self.get("clean_ref_sha256") == ref_sha:
                    cached_ref = cached_self
            if cached_ref is not None:
                cached_hits.append(
                    _build_labeled_row_from_target(
                        rec,
                        ct1_target=cached_ref["ct1_target"],
                        teacher_json=cached_ref["teacher_json"],
                        n_funders=int(cached_ref.get("n_funders", 0)),
                        teacher_prompt_tokens=int(cached_ref.get("teacher_prompt_tokens", 0)),
                        teacher_completion_tokens=int(cached_ref.get("teacher_completion_tokens", 0)),
                        clean_ref_sha256=ref_sha,
                    )
                )
                clean_ref_resolved_count += 1
                continue
            teacher_targets_by_sha.setdefault(ref_sha, clean_ref_stmt)
            pending_teacher_recs.append((rec, ref_sha, True))
            continue

        hit = cached_by_sha.get(sha)
        if hit is not None:
            merged = dict(hit)
            if rec.get("source_bucket"):
                merged["source_bucket"] = rec["source_bucket"]
            if rec.get("statement_language") and rec.get("statement_language") != "unknown":
                merged["statement_language"] = rec["statement_language"]
            for key in PAPER_ID_FIELDS:
                if key in rec and rec[key] is not None and key not in merged:
                    merged[key] = rec[key]
            if isinstance(rec.get("original"), str) and "original" not in merged:
                merged["original"] = rec["original"]
            if guard is not None:
                allowed, _ = guard.is_allowed(merged["statement"], merged)
                if not allowed:
                    continue
            cached_hits.append(merged)
        else:
            teacher_targets_by_sha.setdefault(sha, stmt)
            pending_teacher_recs.append((rec, sha, False))

    logger.info(
        "Labeling partition for %d pool statements: %d gold direct hits, %d cache hits, %d pending rows (%d unique teacher statements)",
        len(pool_records),
        len(gold_direct_hits),
        len(cached_hits),
        len(pending_teacher_recs),
        len(teacher_targets_by_sha),
    )

    encoder: TokenPromptEncoder | None = token_encoder_override
    newly_kept: list[dict[str, Any]] = []
    dropped_error = 0
    dropped_non_stop = 0
    dropped_bijection = 0
    teacher_engine_opened = False

    already_resolved = len(gold_direct_hits) + len(cached_hits)
    if teacher_targets_by_sha and already_resolved >= 5000 and len(teacher_targets_by_sha) <= 32:
        logger.info(
            "Skipping vLLM teacher boot for %d residual uncached rows (<= 32) with %d resolved hits",
            len(teacher_targets_by_sha),
            already_resolved,
        )
        teacher_targets_by_sha.clear()
        pending_teacher_recs.clear()

    unique_teacher_shas = list(teacher_targets_by_sha.keys())
    if unique_teacher_shas:
        if encoder is None:
            encoder = InklingPromptEncoder.from_model(
                v5_vllm_dir,
                prefill_mode=AssistantPrefillMode.DIRECT_TEXT,
                tokenizer_mode=profile.tokenizer_mode,
            )

        statements = [teacher_targets_by_sha[sha] for sha in unique_teacher_shas]
        planner = WindowPlanner(
            budget=profile.budget,
            limits=WindowLimits(
                max_rows=max(1, len(statements)),
                max_unique_statements=max(1, len(statements)),
                max_prompt_tokens=max(1, len(statements) * profile.budget.max_model_len),
                enable_ljf_sort=True,
            ),
            temperature=0.0,
            token_encoder=encoder,
            chat_template_kwargs=profile.chat_template_kwargs_dict(),
            stop_token_ids=profile.stop_token_ids,
            enable_dedup=True,
            cache=None,
        )
        planned = planner.plan_flat_statements(statements, window_seq=0)

        if backend_override is not None:
            backend: InferenceBackend = backend_override
        else:
            conn_spec = BackendConnectionSpec(
                kind="offline",
                model_path_or_repo=str(v5_vllm_dir),
                served_name=profile.served_name,
                engine=profile.engine,
                max_model_len=profile.budget.max_model_len,
            )
            backend = open_backend(conn_spec, profile=profile, token_encoder=encoder)

        teacher_engine_opened = True
        backend.open()
        try:
            completed_list = list(backend.generate_windows([planned.batch]))
            if len(completed_list) != 1:
                raise RuntimeError(f"Expected 1 teacher window, got {len(completed_list)}")
            _, flat_parsed = finalize_window_outputs(
                planned,
                completed_list[0].generations,
                strip_inkling_envelope=profile.uses_inkling_envelope,
                cache=None,
                wire_codec="json",
            )
        finally:
            backend.close()
            del backend
            _release_gpu_memory()

        teacher_by_sha: dict[str, tuple[dict[str, Any] | None, str | None]] = {}
        for target_sha, parsed in zip(unique_teacher_shas, flat_parsed, strict=True):
            if parsed.error is not None or parsed.funders_dicts is None:
                teacher_by_sha[target_sha] = (None, "error")
                continue
            if parsed.stop_reason != "stop":
                teacher_by_sha[target_sha] = (None, "non_stop")
                continue
            ct1_str, bij_err = encode_and_verify_ct1_bijection(parsed.funders_dicts)
            if bij_err is not None or ct1_str is None:
                teacher_by_sha[target_sha] = (None, "bijection")
                continue
            teacher_by_sha[target_sha] = (
                {
                    "ct1_target": ct1_str,
                    "teacher_json": orjson.dumps(parsed.funders_dicts).decode("utf-8"),
                    "n_funders": len(parsed.funders_dicts),
                    "teacher_prompt_tokens": parsed.prompt_tokens,
                    "teacher_completion_tokens": parsed.completion_tokens,
                },
                None,
            )

        for rec, target_sha, is_clean_ref in pending_teacher_recs:
            target_payload, drop_reason = teacher_by_sha[target_sha]
            if target_payload is None:
                if drop_reason == "non_stop":
                    dropped_non_stop += 1
                elif drop_reason == "bijection":
                    dropped_bijection += 1
                else:
                    dropped_error += 1
                continue
            newly_kept.append(
                _build_labeled_row_from_target(
                    rec,
                    ct1_target=target_payload["ct1_target"],
                    teacher_json=target_payload["teacher_json"],
                    n_funders=target_payload["n_funders"],
                    teacher_prompt_tokens=target_payload["teacher_prompt_tokens"],
                    teacher_completion_tokens=target_payload["teacher_completion_tokens"],
                    clean_ref_sha256=target_sha if is_clean_ref else None,
                )
            )
            if is_clean_ref:
                clean_ref_resolved_count += 1
    else:
        logger.info("0 uncached teacher statements remain; skipping vLLM v5 teacher engine launch completely.")
        if (
            encoder is None
            and (v5_vllm_dir / "tokenizer.json").is_file()
            and (v5_vllm_dir / "tiktoken" / "tokenizer.model").is_file()
        ):
            encoder = InklingPromptEncoder.from_model(
                v5_vllm_dir,
                prefill_mode=AssistantPrefillMode.DIRECT_TEXT,
                tokenizer_mode=profile.tokenizer_mode,
            )

    kept_records = gold_direct_hits + cached_hits + newly_kept
    n_kept = len(kept_records)
    empty_targets = sum(1 for r in kept_records if int(r.get("n_funders", 0)) == 0)
    nonempty_targets = n_kept - empty_targets
    total_teacher_json_chars = sum(len(str(r.get("teacher_json", ""))) for r in kept_records)
    total_ct1_chars = sum(len(str(r.get("ct1_target", ""))) for r in kept_records)
    total_teacher_completion_tokens = sum(int(r.get("teacher_completion_tokens", 0)) for r in kept_records)

    teacher_stats: dict[str, Any] = {
        "total_in": len(pool_records),
        "kept": n_kept,
        "gold_direct_hits": len(gold_direct_hits),
        "cache_hits": len(cached_hits),
        "clean_ref_resolved": clean_ref_resolved_count,
        "cache_misses_labeled": len(unique_teacher_shas),
        "cache_loaded_valid": cache_stats["loaded_valid"],
        "cache_rejected_leakage": cache_stats["rejected_leakage"],
        "cache_rejected_bijection": cache_stats["rejected_bijection"],
        "teacher_engine_opened": teacher_engine_opened,
        "dropped_teacher_error": dropped_error,
        "dropped_non_stop": dropped_non_stop,
        "dropped_bijection_mismatch": dropped_bijection,
        "empty_targets": empty_targets,
        "nonempty_targets": nonempty_targets,
        "bijection_verified_rate": 1.0 if n_kept > 0 else 0.0,
        "mean_teacher_json_chars": (total_teacher_json_chars / n_kept) if n_kept else 0.0,
        "mean_ct1_chars": (total_ct1_chars / n_kept) if n_kept else 0.0,
        "char_compression_ratio": (
            (total_teacher_json_chars / total_ct1_chars) if total_ct1_chars > 0 else 0.0
        ),
        "mean_teacher_completion_tokens": (
            (total_teacher_completion_tokens / n_kept) if n_kept else 0.0
        ),
    }

    # Measure exact BPE token compression ratio on kept records.
    if kept_records and encoder is not None and callable(getattr(encoder, "count_output_tokens", None)):
        json_tok_counts = encoder.count_output_tokens([r["teacher_json"] for r in kept_records])
        ct1_tok_counts = encoder.count_output_tokens([r["ct1_target"] for r in kept_records])
        tot_json_toks = sum(json_tok_counts)
        tot_ct1_toks = sum(ct1_tok_counts)
        teacher_stats["mean_teacher_json_bpe_tokens"] = tot_json_toks / len(kept_records)
        teacher_stats["mean_ct1_bpe_tokens"] = tot_ct1_toks / len(kept_records)
        teacher_stats["bpe_token_compression_ratio"] = (
            (tot_json_toks / tot_ct1_toks) if tot_ct1_toks > 0 else 0.0
        )

    if guard is not None:
        guard.assert_dataset_clean(kept_records)

    train_records, val_records = split_train_val(
        kept_records,
        val_fraction=val_fraction,
        max_val=max_val,
        seed=seed,
    )
    train_path = work_dir / "ct1_train.jsonl"
    val_path = work_dir / "ct1_val.jsonl"
    write_jsonl_atomic(train_path, train_records)
    write_jsonl_atomic(val_path, val_records)

    teacher_stats["train_count"] = len(train_records)
    teacher_stats["val_count"] = len(val_records)
    teacher_stats["train_path"] = str(train_path)
    teacher_stats["val_path"] = str(val_path)
    (work_dir / "teacher_labeling_stats.json").write_text(
        json.dumps(teacher_stats, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return teacher_stats


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v5-vllm-dir", type=Path, default=Path("/models/inkling"))
    p.add_argument("--multilingual-mix-dir", type=Path, default=Path("/datasets/multilingual_mix"))
    p.add_argument("--arxiv-parquet-dir", type=Path, default=Path("/datasets/arxiv_stmts/data"))
    p.add_argument("--eval-bundle", type=Path, default=Path("/eval_stage/eval_bundle.tar.gz"))
    p.add_argument("--topup-harvest-dir", type=Path, default=Path("/datasets/topup_harvest"))
    p.add_argument("--upstream-grpo-dir", type=Path, default=Path("/datasets/upstream_grpo"))
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/ct1_work"))
    p.add_argument("--reuse-teacher-cache", type=Path, default=None)
    p.add_argument("--max-train-samples", type=int, default=22000)
    p.add_argument("--arxiv-target", type=int, default=3000)
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--max-val", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    benchmark_parquet = args.arxiv_parquet_dir / _FORBIDDEN_ARXIV_BENCHMARK_SHARD
    guard = LeakageGuard.from_eval_and_benchmark(args.eval_bundle, benchmark_parquet)
    pool, curation_report = curate_disjoint_pool(
        guard=guard,
        multilingual_mix_dir=args.multilingual_mix_dir,
        arxiv_parquet_dir=args.arxiv_parquet_dir,
        eval_bundle=args.eval_bundle,
        topup_harvest_dir=args.topup_harvest_dir,
        upstream_grpo_dir=args.upstream_grpo_dir,
        max_samples=args.max_train_samples,
        arxiv_target=args.arxiv_target,
        seed=args.seed,
    )
    (args.work_dir / "leakage_audit.json").write_text(
        json.dumps(curation_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    stats = run_v5_teacher_labeling(
        pool_records=pool,
        v5_vllm_dir=args.v5_vllm_dir,
        work_dir=args.work_dir,
        guard=guard,
        val_fraction=args.val_fraction,
        max_val=args.max_val,
        seed=args.seed,
        reuse_teacher_cache_dir=args.reuse_teacher_cache,
    )
    print(json.dumps({"curation": curation_report, "teacher_labeling": stats}, indent=2), flush=True)


if __name__ == "__main__":
    main()
