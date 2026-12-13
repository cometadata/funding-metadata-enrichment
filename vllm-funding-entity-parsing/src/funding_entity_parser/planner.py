"""Pure CPU window planner with exact deduplication, token budgeting, LJF sort, and scatter."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading
from typing import Any, Iterator, Literal, Mapping, Sequence

import orjson

from .codecs import (
    VALID_PROMPT_TEMPLATES,
    CompactTupleV1Codec,
    PromptTemplateKind,
    WireCodecKind,
)
from .models import (
    ChatPrompt,
    EncodedPrompt,
    EncodedRequest,
    ParsedStatement,
    RawGeneration,
    TokenPrompt,
    parse_funders_dicts,
)
from .profiles import TokenBudget
from .prompt import build_messages
from .schema import TextFieldMode
from .tokenization import TokenPromptEncoder, strip_inkling_envelope as _strip_inkling_envelope

_CHAT_STATIC_OVERHEAD_TOKENS = 137
_CHAT_CT1_STATIC_OVERHEAD_TOKENS = 64
_ENCODE_CHUNK_ROWS = 256


@dataclass(frozen=True, slots=True)
class WindowLimits:
    """Hard per-window ceilings bounding CPU RAM and offline drain bubbles."""

    max_rows: int = 16384
    max_unique_statements: int = 16384
    max_prompt_tokens: int = 4_000_000
    long_context_token_threshold: int = 4096
    enable_ljf_sort: bool = True

    def __post_init__(self) -> None:
        if self.max_rows <= 0:
            raise ValueError("max_rows must be positive")
        if self.max_unique_statements <= 0:
            raise ValueError("max_unique_statements must be positive")
        if self.max_prompt_tokens <= 0:
            raise ValueError("max_prompt_tokens must be positive")
        if self.long_context_token_threshold <= 0:
            raise ValueError("long_context_token_threshold must be positive")


@dataclass(frozen=True, slots=True)
class SlotRef:
    """Scatter pointer mapping one (row_idx, stmt_idx) to a GPU request or pre-resolved hit."""

    kind: Literal["gpu", "preresolved"]
    index: int


@dataclass(frozen=True, slots=True)
class WindowBatch:
    """Backend-facing immutable request slice containing zero input row dicts or scatter maps."""

    window_seq: int
    requests: tuple[EncodedRequest, ...]


@dataclass(frozen=True, slots=True)
class PlannedWindow:
    """Immutable window owning rows, scatter pointers, pre-resolved outcomes, and GPU batch."""

    window_seq: int
    rows: tuple[dict[str, Any], ...]
    row_slots: tuple[tuple[SlotRef, ...], ...]
    preresolved: tuple[ParsedStatement, ...]
    batch: WindowBatch
    total_statements: int
    cache_hits: int
    within_window_dedup_hits: int
    rejected_too_long: int


class StatementCache:
    """Bounded exact-match LRU cache over verbatim statement strings.

    Guards OrderedDict mutations with a lock so a 1-slot CPU prefetch thread can
    safely read while the main thread commits completed windows. Never caches
    transient HTTP or engine failures.
    """

    def __init__(self, *, max_entries: int = 65_536) -> None:
        if max_entries < 0:
            raise ValueError("max_entries must be non-negative")
        self._max_entries = max_entries
        self._data: OrderedDict[str, ParsedStatement] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def get(self, statement: str) -> ParsedStatement | None:
        if self._max_entries == 0:
            return None
        with self._lock:
            hit = self._data.get(statement)
            if hit is None:
                return None
            self._data.move_to_end(statement)
            return hit

    def put_if_cacheable(self, statement: str, parsed: ParsedStatement) -> None:
        """Store cacheable deterministic outcomes with latency_ms zeroed for reuse."""
        if self._max_entries == 0 or not parsed.cacheable:
            return
        cached = (
            parsed
            if parsed.latency_ms == 0.0
            else ParsedStatement(
                funders_dicts=parsed.funders_dicts,
                raw_text=parsed.raw_text,
                error=parsed.error,
                stop_reason=parsed.stop_reason,
                latency_ms=0.0,
                prompt_tokens=parsed.prompt_tokens,
                completion_tokens=parsed.completion_tokens,
                strict_json_ok=parsed.strict_json_ok,
                cacheable=True,
            )
        )
        with self._lock:
            self._data[statement] = cached
            self._data.move_to_end(statement)
            while len(self._data) > self._max_entries:
                self._data.popitem(last=False)


def check_budget_or_max_tokens(
    statement: str,
    prompt_token_count: int | None,
    budget: TokenBudget,
) -> tuple[int | None, str | None]:
    """Return (request_max_tokens, None) or (None, 'InputTooLong: ...')."""
    if budget.max_input_chars is not None and len(statement) > budget.max_input_chars:
        return None, f"InputTooLong: {len(statement)} chars > {budget.max_input_chars}"

    if prompt_token_count is not None:
        if prompt_token_count > budget.max_prompt_tokens:
            return (
                None,
                f"InputTooLong: {prompt_token_count} prompt tokens > {budget.max_prompt_tokens} "
                f"(max_model_len={budget.max_model_len}, min_output_reserve={budget.min_output_reserve})",
            )
        clamped = min(budget.max_output_tokens, budget.max_model_len - prompt_token_count)
        return clamped, None

    return budget.max_output_tokens, None


def normalize_row_statements(
    row: dict[str, Any],
    *,
    text_field: str,
    mode: TextFieldMode,
) -> list[str | None]:
    """Extract statement strings for a row while respecting LIST_OF_STRINGS vs SCALAR_STRING."""
    value = row.get(text_field)
    if value is None:
        return []

    if mode is TextFieldMode.SCALAR_STRING:
        if not isinstance(value, str):
            raise TypeError(
                f"Expected str for scalar text_field {text_field!r}, got {type(value).__name__}"
            )
        return [value] if value else []

    if mode is TextFieldMode.LIST_OF_STRINGS:
        if isinstance(value, str) or not isinstance(value, Sequence):
            raise TypeError(
                f"Expected sequence of strings for list text_field {text_field!r}, got {type(value).__name__}"
            )
        out: list[str | None] = []
        has_nonempty = False
        for elem in value:
            if elem is None:
                out.append(None)
                continue
            if not isinstance(elem, str):
                raise TypeError(
                    f"Expected string or None elements in {text_field!r}, got {type(elem).__name__}"
                )
            if elem:
                has_nonempty = True
            out.append(elem)
        return out if has_nonempty else []

    raise ValueError(f"Unsupported TextFieldMode {mode!r}")


def _estimate_chat_prompt_tokens(
    statement: str,
    *,
    prompt_template: PromptTemplateKind = "stock_137",
) -> int:
    overhead = (
        _CHAT_CT1_STATIC_OVERHEAD_TOKENS
        if prompt_template == "ct1_b64"
        else _CHAT_STATIC_OVERHEAD_TOKENS
    )
    return overhead + max(1, (len(statement) + 3) // 4)


def _make_empty_statement_parsed() -> ParsedStatement:
    return ParsedStatement(
        funders_dicts=[],
        raw_text="",
        error=None,
        stop_reason="stop",
        latency_ms=0.0,
        prompt_tokens=0,
        completion_tokens=0,
        strict_json_ok=True,
        cacheable=False,
    )


def _make_too_long_parsed(error_msg: str, prompt_tokens: int) -> ParsedStatement:
    return ParsedStatement(
        funders_dicts=None,
        raw_text="",
        error=error_msg,
        stop_reason="error",
        latency_ms=0.0,
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        strict_json_ok=False,
        cacheable=True,
    )


@dataclass(slots=True)
class _PreparedCandidate:
    """Resolved per-statement CPU planning metadata prior to window packing."""

    statement: str
    prompt: EncodedPrompt | None
    prompt_token_count: int
    max_tokens: int | None
    too_long_error: str | None


class _DraftWindow:
    """Mutable builder isolated inside WindowPlanner until frozen into PlannedWindow."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.row_slots: list[tuple[SlotRef, ...]] = []
        self.preresolved: list[ParsedStatement] = []
        self.preresolved_by_stmt: dict[str, int] = {}
        self.gpu_entries: list[_PreparedCandidate] = []
        self.gpu_index_by_stmt: dict[str, int] = {}
        self.prompt_tokens: int = 0
        self.total_statements: int = 0
        self.cache_hits: int = 0
        self.within_window_dedup_hits: int = 0
        self.rejected_too_long: int = 0

    def add_preresolved(self, statement: str, parsed: ParsedStatement, *, dedup: bool) -> SlotRef:
        if dedup and statement in self.preresolved_by_stmt:
            return SlotRef(kind="preresolved", index=self.preresolved_by_stmt[statement])
        idx = len(self.preresolved)
        self.preresolved.append(parsed)
        if dedup:
            self.preresolved_by_stmt[statement] = idx
        return SlotRef(kind="preresolved", index=idx)


class WindowPlanner:
    """Pure planner turning row streams into deduplicated, LJF-sorted PlannedWindows."""

    def __init__(
        self,
        *,
        budget: TokenBudget,
        limits: WindowLimits = WindowLimits(),
        temperature: float = 0.0,
        token_encoder: TokenPromptEncoder | None = None,
        chat_template_kwargs: Mapping[str, object] | None = None,
        stop_token_ids: tuple[int, ...] = (),
        enable_dedup: bool = True,
        cache: StatementCache | None = None,
        prompt_template: PromptTemplateKind = "stock_137",
    ) -> None:
        if temperature < 0.0:
            raise ValueError("temperature must be non-negative")
        if prompt_template not in VALID_PROMPT_TEMPLATES:
            raise ValueError(f"Unsupported prompt_template {prompt_template!r}")
        self._budget = budget
        self._limits = limits
        self._temperature = temperature
        self._token_encoder = token_encoder
        self._chat_template_kwargs: tuple[tuple[str, object], ...] = (
            tuple(chat_template_kwargs.items()) if chat_template_kwargs else ()
        )
        self._chat_stop_token_ids = tuple(stop_token_ids)
        self._dedup_active = enable_dedup and (temperature == 0.0)
        self._cache = cache if self._dedup_active else None
        self._prompt_template: PromptTemplateKind = prompt_template

    @property
    def dedup_active(self) -> bool:
        return self._dedup_active

    def _prepare_candidates(
        self,
        statements: Sequence[str],
        *,
        cache_hits_map: dict[str, ParsedStatement],
    ) -> dict[str, _PreparedCandidate]:
        """Batch-encode unseen statements once and enforce TokenBudget."""
        prepared: dict[str, _PreparedCandidate] = {}
        to_encode: list[str] = []

        for stmt in statements:
            if stmt in prepared or stmt in cache_hits_map:
                continue
            if (
                self._budget.max_input_chars is not None
                and len(stmt) > self._budget.max_input_chars
            ):
                _, err = check_budget_or_max_tokens(stmt, None, self._budget)
                prepared[stmt] = _PreparedCandidate(
                    statement=stmt,
                    prompt=None,
                    prompt_token_count=0,
                    max_tokens=None,
                    too_long_error=err,
                )
                continue
            to_encode.append(stmt)

        if not to_encode:
            return prepared

        if self._token_encoder is not None:
            encoded_ids_list = self._token_encoder.encode_prompt_ids_batch(to_encode)
            stop_ids = self._token_encoder.stop_token_ids
            for stmt, token_ids in zip(to_encode, encoded_ids_list, strict=True):
                tok_count = len(token_ids)
                max_toks, err = check_budget_or_max_tokens(stmt, tok_count, self._budget)
                if max_toks is not None and self._prompt_template == "ct1_b64":
                    max_toks = min(max_toks, 1536)
                if err is not None:
                    prepared[stmt] = _PreparedCandidate(
                        statement=stmt,
                        prompt=None,
                        prompt_token_count=tok_count,
                        max_tokens=None,
                        too_long_error=err,
                    )
                else:
                    prepared[stmt] = _PreparedCandidate(
                        statement=stmt,
                        prompt=TokenPrompt(token_ids=token_ids, stop_token_ids=stop_ids),
                        prompt_token_count=tok_count,
                        max_tokens=max_toks,
                        too_long_error=None,
                    )
        else:
            for stmt in to_encode:
                est_tokens = _estimate_chat_prompt_tokens(
                    stmt,
                    prompt_template=self._prompt_template,
                )
                max_toks, err = check_budget_or_max_tokens(stmt, None, self._budget)
                prompt = ChatPrompt(
                    messages=tuple(
                        build_messages(stmt, prompt_template=self._prompt_template)
                    ),
                    chat_template_kwargs=self._chat_template_kwargs,
                    stop_token_ids=self._chat_stop_token_ids,
                )
                prepared[stmt] = _PreparedCandidate(
                    statement=stmt,
                    prompt=prompt,
                    prompt_token_count=est_tokens,
                    max_tokens=max_toks,
                    too_long_error=err,
                )

        return prepared

    def _row_delta(
        self,
        draft: _DraftWindow,
        stmts: Sequence[str | None],
        cache_hits_map: Mapping[str, ParsedStatement],
        prepared: Mapping[str, _PreparedCandidate],
        *,
        preresolve_empty: bool = False,
    ) -> tuple[int, int]:
        """Compute (added_unique_gpu_requests, added_prompt_tokens) if row joins draft."""
        added_unique = 0
        added_tokens = 0
        seen_in_row: set[str] = set()

        for stmt in stmts:
            if stmt is None or (preresolve_empty and stmt == ""):
                continue
            if stmt in cache_hits_map:
                continue
            cand = prepared[stmt]
            if cand.too_long_error is not None:
                continue
            if self._dedup_active:
                if stmt in draft.gpu_index_by_stmt or stmt in seen_in_row:
                    continue
                seen_in_row.add(stmt)
            added_unique += 1
            added_tokens += cand.prompt_token_count

        return added_unique, added_tokens

    def _admit_row(
        self,
        draft: _DraftWindow,
        row: dict[str, Any],
        stmts: Sequence[str | None],
        cache_hits_map: Mapping[str, ParsedStatement],
        prepared: Mapping[str, _PreparedCandidate],
        *,
        preresolve_empty: bool = False,
    ) -> None:
        slots: list[SlotRef] = []
        for stmt in stmts:
            draft.total_statements += 1
            if stmt is None or (preresolve_empty and stmt == ""):
                slots.append(
                    draft.add_preresolved("", _make_empty_statement_parsed(), dedup=False)
                )
                continue
            cached = cache_hits_map.get(stmt)
            if cached is not None:
                draft.cache_hits += 1
                slots.append(draft.add_preresolved(stmt, cached, dedup=self._dedup_active))
                continue

            cand = prepared[stmt]
            if cand.too_long_error is not None:
                draft.rejected_too_long += 1
                too_long = _make_too_long_parsed(cand.too_long_error, cand.prompt_token_count)
                slots.append(draft.add_preresolved(stmt, too_long, dedup=self._dedup_active))
                continue

            if self._dedup_active and stmt in draft.gpu_index_by_stmt:
                draft.within_window_dedup_hits += 1
                slots.append(SlotRef(kind="gpu", index=draft.gpu_index_by_stmt[stmt]))
                continue

            gpu_idx = len(draft.gpu_entries)
            draft.gpu_entries.append(cand)
            draft.prompt_tokens += cand.prompt_token_count
            if self._dedup_active:
                draft.gpu_index_by_stmt[stmt] = gpu_idx
            slots.append(SlotRef(kind="gpu", index=gpu_idx))

        draft.rows.append(row)
        draft.row_slots.append(tuple(slots))

    def _freeze_window(self, draft: _DraftWindow, *, window_seq: int) -> PlannedWindow:
        n_gpu = len(draft.gpu_entries)
        order = list(range(n_gpu))
        if self._limits.enable_ljf_sort and n_gpu > 1:
            order.sort(key=lambda idx: (-draft.gpu_entries[idx].prompt_token_count, idx))

        old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(order)}
        requests: list[EncodedRequest] = []
        threshold = self._limits.long_context_token_threshold

        for new_idx, old_idx in enumerate(order):
            cand = draft.gpu_entries[old_idx]
            assert cand.prompt is not None and cand.max_tokens is not None
            requests.append(
                EncodedRequest(
                    unique_idx=new_idx,
                    statement=cand.statement,
                    prompt=cand.prompt,
                    prompt_token_count=cand.prompt_token_count,
                    max_tokens=cand.max_tokens,
                    temperature=self._temperature,
                    is_long_context=cand.prompt_token_count >= threshold,
                )
            )

        remapped_slots: tuple[tuple[SlotRef, ...], ...]
        if self._limits.enable_ljf_sort and n_gpu > 1:
            remapped_slots = tuple(
                tuple(
                    SlotRef(kind="gpu", index=old_to_new[slot.index])
                    if slot.kind == "gpu"
                    else slot
                    for slot in row_slot_tuple
                )
                for row_slot_tuple in draft.row_slots
            )
        else:
            remapped_slots = tuple(draft.row_slots)

        return PlannedWindow(
            window_seq=window_seq,
            rows=tuple(draft.rows),
            row_slots=remapped_slots,
            preresolved=tuple(draft.preresolved),
            batch=WindowBatch(window_seq=window_seq, requests=tuple(requests)),
            total_statements=draft.total_statements,
            cache_hits=draft.cache_hits,
            within_window_dedup_hits=draft.within_window_dedup_hits,
            rejected_too_long=draft.rejected_too_long,
        )

    def _lookup_cache(self, statements: Sequence[str]) -> dict[str, ParsedStatement]:
        hits: dict[str, ParsedStatement] = {}
        if self._cache is None:
            return hits
        for stmt in statements:
            if stmt in hits:
                continue
            cached = self._cache.get(stmt)
            if cached is not None:
                hits[stmt] = cached
        return hits

    def plan_rows(
        self,
        rows: Iterator[dict[str, Any]],
        *,
        text_field: str,
        mode: TextFieldMode,
        start_window_seq: int = 0,
    ) -> Iterator[PlannedWindow]:
        """Yield immutable PlannedWindows bounded by rows, unique statements, and prompt tokens."""
        chunk_limit = min(_ENCODE_CHUNK_ROWS, self._limits.max_rows)
        draft = _DraftWindow()
        window_seq = start_window_seq

        while True:
            chunk_rows: list[tuple[dict[str, Any], list[str | None]]] = []
            chunk_stmts: list[str] = []

            for row in rows:
                stmts = normalize_row_statements(row, text_field=text_field, mode=mode)
                if not stmts:
                    continue
                chunk_rows.append((row, stmts))
                chunk_stmts.extend(stmt for stmt in stmts if stmt)
                if len(chunk_rows) >= chunk_limit:
                    break

            if not chunk_rows:
                break

            cache_hits_map = self._lookup_cache(chunk_stmts)
            prepared = self._prepare_candidates(chunk_stmts, cache_hits_map=cache_hits_map)

            for row, stmts in chunk_rows:
                if draft.rows:
                    added_unique, added_tokens = self._row_delta(
                        draft,
                        stmts,
                        cache_hits_map,
                        prepared,
                        preresolve_empty=True,
                    )
                    exceeds_rows = len(draft.rows) + 1 > self._limits.max_rows
                    exceeds_unique = (
                        len(draft.gpu_entries) + added_unique > self._limits.max_unique_statements
                    )
                    exceeds_tokens = (
                        draft.prompt_tokens + added_tokens > self._limits.max_prompt_tokens
                    )
                    if exceeds_rows or exceeds_unique or exceeds_tokens:
                        yield self._freeze_window(draft, window_seq=window_seq)
                        window_seq += 1
                        draft = _DraftWindow()

                self._admit_row(
                    draft,
                    row,
                    stmts,
                    cache_hits_map,
                    prepared,
                    preresolve_empty=True,
                )

        if draft.rows:
            yield self._freeze_window(draft, window_seq=window_seq)

    def plan_flat_statements(
        self,
        statements: Sequence[str],
        *,
        window_seq: int = 0,
    ) -> PlannedWindow:
        """Plan one flat statement batch without splitting across multiple windows."""
        draft = _DraftWindow()
        if not statements:
            return self._freeze_window(draft, window_seq=window_seq)

        cache_hits_map = self._lookup_cache(statements)
        prepared = self._prepare_candidates(statements, cache_hits_map=cache_hits_map)

        for idx, stmt in enumerate(statements):
            self._admit_row(
                draft,
                {"statement_idx": idx, "statement": stmt},
                [stmt],
                cache_hits_map,
                prepared,
            )

        return self._freeze_window(draft, window_seq=window_seq)


def finalize_window_outputs(
    planned: PlannedWindow,
    generations: Sequence[RawGeneration],
    *,
    strip_inkling_envelope: bool,
    cache: StatementCache | None = None,
    wire_codec: WireCodecKind = "json",
) -> tuple[list[dict[str, Any]], list[ParsedStatement]]:
    """Parse GPU outputs, update optional LRU cache, and scatter rows into exact input order."""
    if wire_codec not in ("json", "ct1"):
        raise ValueError(f"Unsupported wire_codec {wire_codec!r}")
    expected = len(planned.batch.requests)
    if len(generations) != expected:
        raise ValueError(
            f"Expected {expected} RawGeneration outputs for window {planned.window_seq}, "
            f"got {len(generations)}"
        )

    gen_by_idx: dict[int, RawGeneration] = {}
    for gen in generations:
        if gen.unique_idx in gen_by_idx:
            raise ValueError(f"Duplicate RawGeneration for unique_idx={gen.unique_idx}")
        gen_by_idx[gen.unique_idx] = gen

    parsed_gpu: list[ParsedStatement] = []
    for req in planned.batch.requests:
        gen = gen_by_idx.get(req.unique_idx)
        if gen is None:
            raise ValueError(f"Missing RawGeneration for unique_idx={req.unique_idx}")

        if gen.error is not None or gen.stop_reason == "error":
            err_msg = gen.error or "EngineError: backend reported stop_reason='error'"
            parsed = ParsedStatement(
                funders_dicts=None,
                raw_text=gen.raw_text,
                error=err_msg,
                stop_reason="error",
                latency_ms=gen.latency_ms,
                prompt_tokens=gen.prompt_tokens,
                completion_tokens=gen.completion_tokens,
                strict_json_ok=False,
                cacheable=False,
            )
        else:
            clean_raw = (
                _strip_inkling_envelope(gen.raw_text)
                if strip_inkling_envelope
                else gen.raw_text
            )
            if wire_codec == "ct1":
                try:
                    funders_dicts: list[dict[str, Any]] | None = (
                        CompactTupleV1Codec.decode_to_dicts(clean_raw)
                    )
                except ValueError as exc:
                    funders_dicts = None
                    parse_err: str | None = f"ParseError: Invalid CT1 output: {exc}"
                    strict_ok = False
                else:
                    clean_raw = orjson.dumps(funders_dicts).decode("utf-8")
                    parse_err = None
                    strict_ok = True
            else:
                funders_dicts, parse_err, strict_ok = parse_funders_dicts(
                    clean_raw,
                    strip_inkling_envelope=False,
                    stop_reason=gen.stop_reason,
                )

            if gen.stop_reason == "loop_guard" and parse_err is None:
                funders_dicts = None
                parse_err = "LoopGuardError: generation aborted due to repetition loop"
                strict_ok = False

            is_cacheable = parse_err is None and gen.stop_reason == "stop"
            parsed = ParsedStatement(
                funders_dicts=funders_dicts,
                raw_text=clean_raw,
                error=parse_err,
                stop_reason=gen.stop_reason,
                latency_ms=gen.latency_ms,
                prompt_tokens=gen.prompt_tokens,
                completion_tokens=gen.completion_tokens,
                strict_json_ok=strict_ok,
                cacheable=is_cacheable,
            )

        parsed_gpu.append(parsed)
        if cache is not None and req.temperature == 0.0:
            cache.put_if_cacheable(req.statement, parsed)

    output_rows: list[dict[str, Any]] = []
    flat_parsed: list[ParsedStatement] = []
    seen_gpu_indices: set[int] = set()

    for row, slots in zip(planned.rows, planned.row_slots, strict=True):
        extracted_funders: list[list[dict[str, Any]] | None] = []
        extraction_raw: list[str] = []
        extraction_error: list[str | None] = []
        extraction_latency_ms: list[float] = []
        extraction_prompt_tokens: list[int] = []
        extraction_completion_tokens: list[int] = []

        for slot in slots:
            if slot.kind == "gpu":
                item = parsed_gpu[slot.index]
                if slot.index in seen_gpu_indices:
                    item_out = ParsedStatement(
                        funders_dicts=item.funders_dicts,
                        raw_text=item.raw_text,
                        error=item.error,
                        stop_reason=item.stop_reason,
                        latency_ms=0.0,
                        prompt_tokens=item.prompt_tokens,
                        completion_tokens=item.completion_tokens,
                        strict_json_ok=item.strict_json_ok,
                        cacheable=item.cacheable,
                    )
                else:
                    seen_gpu_indices.add(slot.index)
                    item_out = item
            else:
                item_out = planned.preresolved[slot.index]

            extracted_funders.append(item_out.funders_dicts)
            extraction_raw.append(item_out.raw_text)
            extraction_error.append(item_out.error)
            extraction_latency_ms.append(item_out.latency_ms)
            extraction_prompt_tokens.append(item_out.prompt_tokens)
            extraction_completion_tokens.append(item_out.completion_tokens)
            flat_parsed.append(item_out)

        out_row = dict(row)
        out_row["extracted_funders"] = extracted_funders
        out_row["extraction_raw"] = extraction_raw
        out_row["extraction_error"] = extraction_error
        out_row["extraction_latency_ms"] = extraction_latency_ms
        out_row["extraction_prompt_tokens"] = extraction_prompt_tokens
        out_row["extraction_completion_tokens"] = extraction_completion_tokens
        output_rows.append(out_row)

    return output_rows, flat_parsed
