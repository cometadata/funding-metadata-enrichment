"""Injection-safe direct token-ID prompt encoding and envelope stripping for Inkling 2 Mini."""

from __future__ import annotations

import base64
from enum import IntEnum
from pathlib import Path
import re
from typing import Any, Protocol, Sequence, runtime_checkable

import orjson
import tiktoken

from .codecs import (
    PromptTemplateKind,
    VALID_PROMPT_TEMPLATES,
    detect_model_prompt_template,
)
from .profiles import AssistantPrefillMode, TokenizerMode
from .prompt import CT1_SYSTEM_PROMPT, SYSTEM_PROMPT, USER_TEMPLATE

INKLING_SPECIAL_TOKEN_START = 199998


class InklingControlTokens(IntEnum):
    """Control token IDs from Inkling 2 Mini tokenizer_config.json."""

    MESSAGE_USER = 200000
    MESSAGE_MODEL = 200001
    MESSAGE_SYSTEM = 200002
    MESSAGE_TOOL = 200003
    CONTENT_TEXT = 200004
    CONTENT_IMAGE = 200005
    END_SAMPLING = 200006
    CONTENT_THINKING = 200008
    END_MESSAGE = 200010


INKLING_STATIC_PREFIX_135: tuple[int, ...] = (
    200002, 200004, 1735, 149914, 149916, 161643, 149922, 154244, 279, 171774,
    158975, 161644, 149920, 157346, 162517, 13, 158183, 149878, 158975, 153014,
    11, 154244, 149971, 149983, 1088, 82, 149880, 150029, 151581, 192699,
    13, 159049, 149878, 198394, 150837, 149879, 149983, 1088, 150570, 82,
    13, 154736, 149983, 1088, 150008, 25, 198, 12, 196980, 69,
    1088, 62, 930, 1, 25, 150379, 149918, 150598, 198, 12,
    196980, 31071, 82, 1, 25, 150837, 149879, 150570, 82, 149899,
    196980, 31071, 62, 73165, 1, 196976, 1525, 149879, 157207, 8,
    11, 196980, 87391, 62, 4970, 1, 196976, 1525, 149879, 157207,
    8, 11, 149880, 196980, 31071, 62, 1866, 1, 196976, 1525,
    149879, 157207, 8, 198, 72358, 220, 147896, 149876, 198394, 150837,
    11, 149923, 150064, 150311, 13, 200010, 200002, 200004, 34182, 279,
    154554, 150628, 25, 220, 15, 200010, 200000, 200004, 80692, 158975,
    150247, 149920, 149876, 150325, 153014,
)
INKLING_STATIC_PREFIX_137: tuple[int, ...] = INKLING_STATIC_PREFIX_135 + (25, 68014)

INKLING_CT1_STATIC_PREFIX_62: tuple[int, ...] = (
    INKLING_STATIC_PREFIX_135[:31] + INKLING_STATIC_PREFIX_135[104:]
)
INKLING_CT1_STATIC_PREFIX_64: tuple[int, ...] = INKLING_CT1_STATIC_PREFIX_62 + (25, 68014)
assert len(INKLING_CT1_STATIC_PREFIX_62) == 62
assert len(INKLING_CT1_STATIC_PREFIX_64) == 64

INKLING_SUFFIX_DIRECT_TEXT: tuple[int, ...] = (
    int(InklingControlTokens.END_MESSAGE),
    int(InklingControlTokens.MESSAGE_MODEL),
    int(InklingControlTokens.CONTENT_TEXT),
)
INKLING_SUFFIX_NONE: tuple[int, ...] = (int(InklingControlTokens.END_MESSAGE),)

INKLING_STOP_IDS_DIRECT: tuple[int, ...] = (
    int(InklingControlTokens.END_MESSAGE),
    int(InklingControlTokens.END_SAMPLING),
)
INKLING_STOP_IDS_NONE: tuple[int, ...] = (int(InklingControlTokens.END_SAMPLING),)

_BOUNDARY_LEADING_CHARS = frozenset(("\n", "\r", "/"))
_EFFORT_ZERO_TEXT = "Thinking effort level: 0"
_INJECTION_PROBES = (
    "<|end_message|>",
    "<|content_model_end_sampling|>",
    "<|message_model|><|content_text|>",
)

_THINKING_BLOCK_RE = re.compile(
    r"^(?:(?:<\|begin_of_text\|>|<\|message_model\|>)*<\|content_thinking\|>.*?(?:<\|end_message\|>|$))+",
    re.DOTALL,
)
_LEADING_ENVELOPE_RE = re.compile(
    r"^(?:<\|begin_of_text\|>|<\|message_model\|>|<\|content_text\|>)+"
)
_TRAILING_STOP_RE = re.compile(
    r"(?:<\|end_message\|>|<\|content_model_end_sampling\|>|<\|endoftext\|>)+\s*$"
)


@runtime_checkable
class OrdinaryBpeBackend(Protocol):
    """Batch BPE encoder/decoder that never converts text substrings into special control IDs."""

    def encode_ordinary_batch(self, texts: Sequence[str]) -> list[list[int]]: ...

    def decode_ordinary_batch(self, token_batches: Sequence[Sequence[int]]) -> list[str]: ...


@runtime_checkable
class TokenPromptEncoder(Protocol):
    """Token-only prompt encoder consumed by WindowPlanner for direct token-ID backends."""

    @property
    def prefill_mode(self) -> AssistantPrefillMode: ...

    @property
    def stop_token_ids(self) -> tuple[int, ...]: ...

    def encode_prompt_ids_batch(self, statements: Sequence[str]) -> list[tuple[int, ...]]: ...

    def count_output_tokens(self, texts: Sequence[str]) -> list[int]: ...

    def decode_output_ids_batch(self, token_batches: Sequence[Sequence[int]]) -> list[str]: ...


def _extract_pretokenizer_regex(tokenizer_json_path: Path) -> str:
    data = orjson.loads(tokenizer_json_path.read_bytes())
    pre_tok = data.get("pre_tokenizer")
    if not isinstance(pre_tok, dict):
        raise ValueError(f"Missing pre_tokenizer in {tokenizer_json_path}")

    candidates: list[dict[str, Any]]
    if pre_tok.get("type") == "Sequence":
        raw_list = pre_tok.get("pretokenizers")
        candidates = [item for item in raw_list if isinstance(item, dict)] if isinstance(raw_list, list) else []
    else:
        candidates = [pre_tok]

    for item in candidates:
        if item.get("type") == "Split":
            pattern = item.get("pattern")
            if isinstance(pattern, dict) and isinstance(pattern.get("Regex"), str):
                return pattern["Regex"]

    raise ValueError(f"Could not locate Split Regex pre-tokenizer in {tokenizer_json_path}")


def _load_ordinary_mergeable_ranks(tokenizer_model_path: Path) -> dict[bytes, int]:
    ranks: dict[bytes, int] = {}
    with tokenizer_model_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            token_b64, rank_str = stripped.split()
            rank = int(rank_str)
            # Exclude special control tokens (>= 199998) so literal tags stay ordinary text.
            if rank >= INKLING_SPECIAL_TOKEN_START:
                continue
            ranks[base64.b64decode(token_b64)] = rank
    if not ranks:
        raise ValueError(f"No ordinary BPE ranks found in {tokenizer_model_path}")
    return ranks


def _resolve_tokenizer_files(model_id_or_path: str | Path) -> tuple[Path, Path]:
    local_root = Path(model_id_or_path)
    if local_root.is_dir():
        model_file = local_root / "tiktoken" / "tokenizer.model"
        json_file = local_root / "tokenizer.json"
        if not model_file.is_file():
            raise FileNotFoundError(f"Missing tiktoken/tokenizer.model in {local_root}")
        if not json_file.is_file():
            raise FileNotFoundError(f"Missing tokenizer.json in {local_root}")
        return model_file, json_file

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to download remote Inkling tokenizer files; "
            "pass a local model directory or install huggingface-hub."
        ) from exc

    repo_id = str(model_id_or_path)
    model_file = Path(hf_hub_download(repo_id=repo_id, filename="tiktoken/tokenizer.model"))
    json_file = Path(hf_hub_download(repo_id=repo_id, filename="tokenizer.json"))
    return model_file, json_file


class TiktokenOrdinaryBpe:
    """Fast Rust tiktoken encoder loaded strictly with ordinary H200k ranks."""

    def __init__(
        self,
        *,
        tokenizer_model_path: Path,
        tokenizer_json_path: Path,
        num_threads: int = 8,
    ) -> None:
        if num_threads <= 0:
            raise ValueError("num_threads must be positive")
        pat_str = _extract_pretokenizer_regex(tokenizer_json_path)
        mergeable_ranks = _load_ordinary_mergeable_ranks(tokenizer_model_path)
        self._num_threads = num_threads
        self._encoding = tiktoken.Encoding(
            name=f"inkling_h200k_ordinary_{tokenizer_model_path.parent.parent.name}",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens={},
        )

    @classmethod
    def from_model(
        cls,
        model_id_or_path: str | Path,
        *,
        num_threads: int = 8,
    ) -> TiktokenOrdinaryBpe:
        model_file, json_file = _resolve_tokenizer_files(model_id_or_path)
        return cls(
            tokenizer_model_path=model_file,
            tokenizer_json_path=json_file,
            num_threads=num_threads,
        )

    def encode_ordinary_batch(self, texts: Sequence[str]) -> list[list[int]]:
        if not texts:
            return []
        return self._encoding.encode_ordinary_batch(list(texts), num_threads=self._num_threads)

    def decode_ordinary_batch(self, token_batches: Sequence[Sequence[int]]) -> list[str]:
        if not token_batches:
            return []
        return self._encoding.decode_batch(
            [list(batch) for batch in token_batches],
            num_threads=self._num_threads,
        )


class NativeH200kOrdinaryBpe:
    """Optional native H200k ordinary encoder wrapping tml_renderers lazily."""

    def __init__(self, tokenizer: Any | None = None) -> None:
        if tokenizer is None:
            try:
                from tml_renderers.tokenizers import H200kBaseChatTokenizer
            except ImportError as exc:
                raise ImportError(
                    "tokenizer_mode='native' requires tml_renderers.tokenizers.H200kBaseChatTokenizer"
                ) from exc
            tokenizer = H200kBaseChatTokenizer()
        self._tokenizer = tokenizer

    def encode_ordinary_batch(self, texts: Sequence[str]) -> list[list[int]]:
        if not texts:
            return []
        batch_fn = getattr(self._tokenizer, "encode_ordinary_batch", None)
        if callable(batch_fn):
            return [list(ids) for ids in batch_fn(list(texts))]
        return [list(self._tokenizer.encode_ordinary(text)) for text in texts]

    def decode_ordinary_batch(self, token_batches: Sequence[Sequence[int]]) -> list[str]:
        if not token_batches:
            return []
        batch_fn = getattr(self._tokenizer, "decode_batch", None)
        if callable(batch_fn):
            return [str(text) for text in batch_fn([list(batch) for batch in token_batches])]
        return [str(self._tokenizer.decode(list(batch))) for batch in token_batches]


class InklingPromptEncoder:
    """Bit-exact Inkling 2 Mini prompt encoder with startup prefix and injection verification."""

    def __init__(
        self,
        ordinary_bpe: OrdinaryBpeBackend,
        *,
        prefill_mode: AssistantPrefillMode = AssistantPrefillMode.DIRECT_TEXT,
        verify_prefix: bool = True,
        prompt_template: PromptTemplateKind = "stock_137",
    ) -> None:
        if not isinstance(prefill_mode, AssistantPrefillMode):
            raise TypeError(f"prefill_mode must be AssistantPrefillMode, got {prefill_mode!r}")
        if prompt_template not in VALID_PROMPT_TEMPLATES:
            raise ValueError(f"Unsupported prompt_template {prompt_template!r}")
        self._bpe = ordinary_bpe
        self._prefill_mode = prefill_mode
        self._prompt_template: PromptTemplateKind = prompt_template
        if prompt_template == "ct1_b64":
            self._prefix_boundary = INKLING_CT1_STATIC_PREFIX_62
            self._prefix_full = INKLING_CT1_STATIC_PREFIX_64
        else:
            self._prefix_boundary = INKLING_STATIC_PREFIX_135
            self._prefix_full = INKLING_STATIC_PREFIX_137
        if prefill_mode is AssistantPrefillMode.DIRECT_TEXT:
            self._suffix = INKLING_SUFFIX_DIRECT_TEXT
            self._stop_token_ids = INKLING_STOP_IDS_DIRECT
        else:
            self._suffix = INKLING_SUFFIX_NONE
            self._stop_token_ids = INKLING_STOP_IDS_NONE

        if verify_prefix:
            self._verify_invariants()

    def _verify_invariants(self) -> None:
        user_prefix_full = USER_TEMPLATE.format(statement="")
        if not user_prefix_full.endswith(":\n\n"):
            raise ValueError(
                "USER_TEMPLATE prefix must end with ':\\n\\n' for H200k boundary guard parity"
            )
        user_prefix_head = user_prefix_full[:-3]

        encoded = self._bpe.encode_ordinary_batch(
            [
                SYSTEM_PROMPT,
                CT1_SYSTEM_PROMPT,
                _EFFORT_ZERO_TEXT,
                user_prefix_head,
                user_prefix_full,
                *_INJECTION_PROBES,
            ]
        )
        sys_ids, ct1_sys_ids, effort_ids, head_ids, full_user_ids = encoded[:5]
        probe_results = encoded[5:]

        derived_135 = (
            int(InklingControlTokens.MESSAGE_SYSTEM),
            int(InklingControlTokens.CONTENT_TEXT),
            *sys_ids,
            int(InklingControlTokens.END_MESSAGE),
            int(InklingControlTokens.MESSAGE_SYSTEM),
            int(InklingControlTokens.CONTENT_TEXT),
            *effort_ids,
            int(InklingControlTokens.END_MESSAGE),
            int(InklingControlTokens.MESSAGE_USER),
            int(InklingControlTokens.CONTENT_TEXT),
            *head_ids,
        )
        if derived_135 != INKLING_STATIC_PREFIX_135:
            raise ValueError(
                "Tokenizer mismatch on 135-token Inkling static prefix; "
                f"got {len(derived_135)} tokens instead of {len(INKLING_STATIC_PREFIX_135)}"
            )

        derived_137 = (
            int(InklingControlTokens.MESSAGE_SYSTEM),
            int(InklingControlTokens.CONTENT_TEXT),
            *sys_ids,
            int(InklingControlTokens.END_MESSAGE),
            int(InklingControlTokens.MESSAGE_SYSTEM),
            int(InklingControlTokens.CONTENT_TEXT),
            *effort_ids,
            int(InklingControlTokens.END_MESSAGE),
            int(InklingControlTokens.MESSAGE_USER),
            int(InklingControlTokens.CONTENT_TEXT),
            *full_user_ids,
        )
        if derived_137 != INKLING_STATIC_PREFIX_137:
            raise ValueError(
                "Tokenizer mismatch on 137-token Inkling static prefix; "
                f"got {len(derived_137)} tokens instead of {len(INKLING_STATIC_PREFIX_137)}"
            )

        derived_62 = (
            int(InklingControlTokens.MESSAGE_SYSTEM),
            int(InklingControlTokens.CONTENT_TEXT),
            *ct1_sys_ids,
            int(InklingControlTokens.END_MESSAGE),
            int(InklingControlTokens.MESSAGE_SYSTEM),
            int(InklingControlTokens.CONTENT_TEXT),
            *effort_ids,
            int(InklingControlTokens.END_MESSAGE),
            int(InklingControlTokens.MESSAGE_USER),
            int(InklingControlTokens.CONTENT_TEXT),
            *head_ids,
        )
        if derived_62 != INKLING_CT1_STATIC_PREFIX_62:
            raise ValueError(
                "Tokenizer mismatch on 62-token Inkling CT1 static prefix; "
                f"got {len(derived_62)} tokens instead of {len(INKLING_CT1_STATIC_PREFIX_62)}"
            )

        derived_64 = (
            int(InklingControlTokens.MESSAGE_SYSTEM),
            int(InklingControlTokens.CONTENT_TEXT),
            *ct1_sys_ids,
            int(InklingControlTokens.END_MESSAGE),
            int(InklingControlTokens.MESSAGE_SYSTEM),
            int(InklingControlTokens.CONTENT_TEXT),
            *effort_ids,
            int(InklingControlTokens.END_MESSAGE),
            int(InklingControlTokens.MESSAGE_USER),
            int(InklingControlTokens.CONTENT_TEXT),
            *full_user_ids,
        )
        if derived_64 != INKLING_CT1_STATIC_PREFIX_64:
            raise ValueError(
                "Tokenizer mismatch on 64-token Inkling CT1 static prefix; "
                f"got {len(derived_64)} tokens instead of {len(INKLING_CT1_STATIC_PREFIX_64)}"
            )

        for probe, ids in zip(_INJECTION_PROBES, probe_results, strict=True):
            if not ids or any(tok >= INKLING_SPECIAL_TOKEN_START for tok in ids):
                raise ValueError(
                    f"OrdinaryBpeBackend leaked special control token ID for literal probe {probe!r}: {ids}"
                )

    @classmethod
    def from_model(
        cls,
        model_id_or_path: str | Path,
        *,
        prefill_mode: AssistantPrefillMode = AssistantPrefillMode.DIRECT_TEXT,
        tokenizer_mode: TokenizerMode = "tiktoken",
        num_threads: int = 8,
        verify_prefix: bool = True,
        prompt_template: PromptTemplateKind | None = None,
    ) -> InklingPromptEncoder:
        resolved_template = (
            prompt_template
            if prompt_template is not None
            else detect_model_prompt_template(model_id_or_path, "stock_137")
        )
        if tokenizer_mode == "native":
            backend: OrdinaryBpeBackend = NativeH200kOrdinaryBpe()
        elif tokenizer_mode == "tiktoken":
            backend = TiktokenOrdinaryBpe.from_model(
                model_id_or_path,
                num_threads=num_threads,
            )
        else:
            raise ValueError(f"Unsupported tokenizer_mode {tokenizer_mode!r}")
        return cls(
            backend,
            prefill_mode=prefill_mode,
            verify_prefix=verify_prefix,
            prompt_template=resolved_template,
        )

    @property
    def prompt_template(self) -> PromptTemplateKind:
        return self._prompt_template

    @property
    def prefill_mode(self) -> AssistantPrefillMode:
        return self._prefill_mode

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        return self._stop_token_ids

    @property
    def suffix_token_ids(self) -> tuple[int, ...]:
        return self._suffix

    def encode_prompt_ids_batch(self, statements: Sequence[str]) -> list[tuple[int, ...]]:
        """Batch-encode statements with H200k boundary merge parity on leading \\n, \\r, or /."""
        if not statements:
            return []

        batch_inputs: list[str] = []
        uses_boundary_prefix: list[bool] = []
        for stmt in statements:
            # H200k regex `?[^\s\p{L}\p{N}]+[\r\n/]*` can merge `:` or `\n\n` with leading `\n`, `\r`, or `/`.
            if stmt and stmt[0] in _BOUNDARY_LEADING_CHARS:
                uses_boundary_prefix.append(True)
                batch_inputs.append(":\n\n" + stmt)
            else:
                uses_boundary_prefix.append(False)
                batch_inputs.append(stmt)

        encoded_bodies = self._bpe.encode_ordinary_batch(batch_inputs)
        if len(encoded_bodies) != len(statements):
            raise ValueError(
                f"OrdinaryBpeBackend returned {len(encoded_bodies)} sequences for {len(statements)} inputs"
            )

        suffix = self._suffix
        prefix_boundary = self._prefix_boundary
        prefix_full = self._prefix_full
        prompts: list[tuple[int, ...]] = []
        for is_boundary, body_ids in zip(uses_boundary_prefix, encoded_bodies, strict=True):
            prefix = prefix_boundary if is_boundary else prefix_full
            prompts.append(prefix + tuple(body_ids) + suffix)
        return prompts

    def encode_prompt_ids(self, statement: str) -> tuple[int, ...]:
        return self.encode_prompt_ids_batch([statement])[0]

    def count_output_tokens(self, texts: Sequence[str]) -> list[int]:
        if not texts:
            return []
        return [len(ids) for ids in self._bpe.encode_ordinary_batch(texts)]

    def decode_output_ids_batch(self, token_batches: Sequence[Sequence[int]]) -> list[str]:
        """Strip Inkling special control/thinking token IDs and batch-decode via BPE."""
        if not token_batches:
            return []
        cleaned = [strip_inkling_special_token_ids(batch) for batch in token_batches]
        return self._bpe.decode_ordinary_batch(cleaned)


def strip_inkling_special_token_ids(token_ids: Sequence[int]) -> list[int]:
    """Drop Inkling control token IDs and thinking blocks before ordinary BPE decode."""
    out: list[int] = []
    in_thinking = False
    thinking_id = int(InklingControlTokens.CONTENT_THINKING)
    end_msg_id = int(InklingControlTokens.END_MESSAGE)
    for tok in token_ids:
        if in_thinking:
            if tok == end_msg_id:
                in_thinking = False
            continue
        if tok == thinking_id:
            in_thinking = True
            continue
        if 0 <= tok < INKLING_SPECIAL_TOKEN_START:
            out.append(tok)
    return out


def strip_inkling_envelope(raw_text: str) -> str:
    """Strip Inkling wire control tokens and discard thinking blocks idempotently."""
    if "<|" not in raw_text:
        return raw_text

    cleaned = raw_text
    while True:
        updated = _THINKING_BLOCK_RE.sub("", cleaned)
        updated = _LEADING_ENVELOPE_RE.sub("", updated)
        updated = _TRAILING_STOP_RE.sub("", updated)
        if updated == cleaned:
            return updated
        cleaned = updated
