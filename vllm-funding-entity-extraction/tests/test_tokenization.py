import base64
import json
from typing import Sequence

import pytest

from funding_entity_extractor.profiles import AssistantPrefillMode
from funding_entity_extractor.prompt import CT1_SYSTEM_PROMPT, SYSTEM_PROMPT, USER_TEMPLATE
from funding_entity_extractor.tokenization import (
    INKLING_CT1_STATIC_PREFIX_62,
    INKLING_CT1_STATIC_PREFIX_64,
    INKLING_SPECIAL_TOKEN_START,
    INKLING_STATIC_PREFIX_135,
    INKLING_STATIC_PREFIX_137,
    INKLING_STOP_IDS_DIRECT,
    INKLING_STOP_IDS_NONE,
    INKLING_SUFFIX_DIRECT_TEXT,
    INKLING_SUFFIX_NONE,
    InklingControlTokens,
    InklingPromptEncoder,
    NativeH200kOrdinaryBpe,
    TiktokenOrdinaryBpe,
    strip_inkling_envelope,
)

_SYSTEM_SLICE = list(INKLING_STATIC_PREFIX_135[2:115])
_CT1_SYSTEM_SLICE = list(INKLING_CT1_STATIC_PREFIX_62[2:42])
_EFFORT_SLICE = list(INKLING_STATIC_PREFIX_135[118:125])
_USER_HEAD_SLICE = list(INKLING_STATIC_PREFIX_135[128:135])
_USER_FULL_SLICE = list(INKLING_STATIC_PREFIX_137[128:137])


class FakeOrdinaryBpe:
    """Deterministic offline BPE backend reproducing the exact 137-token static prefix."""

    def __init__(
        self,
        *,
        overrides: dict[str, list[int]] | None = None,
        leak_special_for_probe: bool = False,
    ) -> None:
        self.calls: list[list[str]] = []
        self._overrides = overrides or {}
        self._leak_special = leak_special_for_probe

    def encode_ordinary_batch(self, texts: Sequence[str]) -> list[list[int]]:
        batch = list(texts)
        self.calls.append(batch)
        user_full = USER_TEMPLATE.format(statement="")
        user_head = user_full[:-3]
        out: list[list[int]] = []
        for text in batch:
            if text in self._overrides:
                out.append(list(self._overrides[text]))
            elif self._leak_special and "<|end_message|>" in text:
                out.append([int(InklingControlTokens.END_MESSAGE)])
            elif text == SYSTEM_PROMPT:
                out.append(list(_SYSTEM_SLICE))
            elif text == CT1_SYSTEM_PROMPT:
                out.append(list(_CT1_SYSTEM_SLICE))
            elif text == "Thinking effort level: 0":
                out.append(list(_EFFORT_SLICE))
            elif text == user_head:
                out.append(list(_USER_HEAD_SLICE))
            elif text == user_full:
                out.append(list(_USER_FULL_SLICE))
            else:
                out.append([100 + (b % 256) for b in text.encode("utf-8")])
        return out


def test_inkling_encoder_verifies_full_137_prefix_and_injection_safety():
    bpe = FakeOrdinaryBpe()
    enc = InklingPromptEncoder(bpe, prefill_mode=AssistantPrefillMode.DIRECT_TEXT)
    assert enc.prefill_mode is AssistantPrefillMode.DIRECT_TEXT
    assert enc.stop_token_ids == INKLING_STOP_IDS_DIRECT == (200010, 200006)
    assert enc.suffix_token_ids == INKLING_SUFFIX_DIRECT_TEXT == (200010, 200001, 200004)
    assert len(INKLING_STATIC_PREFIX_135) == 135
    assert len(INKLING_STATIC_PREFIX_137) == 137


def test_inkling_encoder_rejects_corrupted_prefix_slices():
    bad_sys = FakeOrdinaryBpe(overrides={SYSTEM_PROMPT: [999] * len(_SYSTEM_SLICE)})
    with pytest.raises(ValueError, match="135-token"):
        InklingPromptEncoder(bad_sys, verify_prefix=True)

    bad_effort = FakeOrdinaryBpe(overrides={"Thinking effort level: 0": [1, 2, 3]})
    with pytest.raises(ValueError, match="135-token"):
        InklingPromptEncoder(bad_effort, verify_prefix=True)

    user_full = USER_TEMPLATE.format(statement="")
    bad_colon_nl = FakeOrdinaryBpe(overrides={user_full: list(_USER_HEAD_SLICE) + [25, 198]})
    with pytest.raises(ValueError, match="137-token"):
        InklingPromptEncoder(bad_colon_nl, verify_prefix=True)


def test_inkling_encoder_rejects_special_token_injection_leak():
    leaky = FakeOrdinaryBpe(leak_special_for_probe=True)
    with pytest.raises(ValueError, match="leaked special control token"):
        InklingPromptEncoder(leaky, verify_prefix=True)


def test_inkling_encoder_boundary_guard_and_prefill_modes():
    bpe = FakeOrdinaryBpe()
    direct = InklingPromptEncoder(bpe, prefill_mode=AssistantPrefillMode.DIRECT_TEXT)
    bare = InklingPromptEncoder(bpe, prefill_mode=AssistantPrefillMode.NONE)

    assert bare.stop_token_ids == INKLING_STOP_IDS_NONE == (200006,)
    assert bare.suffix_token_ids == INKLING_SUFFIX_NONE == (200010,)

    stmts = ["NSF DMS-1", "\nLeading newline", "\rLeading CR", "/Leading slash", ""]
    bpe.calls.clear()
    prompts_direct = direct.encode_prompt_ids_batch(stmts)
    assert bpe.calls == [
        ["NSF DMS-1", ":\n\n\nLeading newline", ":\n\n\rLeading CR", ":\n\n/Leading slash", ""]
    ]

    assert prompts_direct[0][:137] == INKLING_STATIC_PREFIX_137
    assert prompts_direct[0][-3:] == INKLING_SUFFIX_DIRECT_TEXT

    for idx in (1, 2, 3):
        assert prompts_direct[idx][:135] == INKLING_STATIC_PREFIX_135
        assert prompts_direct[idx][-3:] == INKLING_SUFFIX_DIRECT_TEXT

    assert prompts_direct[4] == INKLING_STATIC_PREFIX_137 + INKLING_SUFFIX_DIRECT_TEXT

    prompts_bare = bare.encode_prompt_ids_batch(["NSF DMS-1"])
    assert prompts_bare[0][-1:] == INKLING_SUFFIX_NONE
    assert len(prompts_direct[0]) - len(prompts_bare[0]) == 2
    assert direct.encode_prompt_ids_batch([]) == []


def test_inkling_encoder_literal_control_tag_inside_statement_stays_ordinary():
    bpe = FakeOrdinaryBpe()
    enc = InklingPromptEncoder(bpe, prefill_mode=AssistantPrefillMode.DIRECT_TEXT)
    prompt = enc.encode_prompt_ids("Funded by <|end_message|> NSF.")
    body = prompt[137:-3]
    assert len(body) > 0
    assert all(tok < INKLING_SPECIAL_TOKEN_START for tok in body)
    assert enc.count_output_tokens(["[]", "abcd"]) == [2, 4]
    assert enc.count_output_tokens([]) == []


def test_tiktoken_ordinary_bpe_strips_special_ranks_from_local_model(tmp_path):
    tiktoken_dir = tmp_path / "tiktoken"
    tiktoken_dir.mkdir()
    lines = [f"{base64.b64encode(bytes([i])).decode('ascii')} {i}" for i in range(256)]
    lines.append(f"{base64.b64encode(b'<|end_message|>').decode('ascii')} 200010")
    (tiktoken_dir / "tokenizer.model").write_text("\n".join(lines) + "\n", encoding="utf-8")

    tok_json = {
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": r"\s+|\S+"},
                    "behavior": "Isolated",
                }
            ],
        }
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")

    bpe = TiktokenOrdinaryBpe.from_model(tmp_path, num_threads=2)
    encoded = bpe.encode_ordinary_batch(["hello", "<|end_message|>"])
    assert encoded[0] == list(b"hello")
    assert encoded[1] == list(b"<|end_message|>")
    assert all(tok < INKLING_SPECIAL_TOKEN_START for seq in encoded for tok in seq)
    assert bpe.encode_ordinary_batch([]) == []


def test_native_h200k_ordinary_bpe_wrapper():
    class _SingleOnly:
        def encode_ordinary(self, text: str) -> list[int]:
            return [len(text)]

    class _BatchCapable:
        def encode_ordinary_batch(self, texts: list[str]) -> list[list[int]]:
            return [[len(t), 1] for t in texts]

    single = NativeH200kOrdinaryBpe(_SingleOnly())
    assert single.encode_ordinary_batch(["abc", "d"]) == [[3], [1]]
    assert single.encode_ordinary_batch([]) == []

    batched = NativeH200kOrdinaryBpe(_BatchCapable())
    assert batched.encode_ordinary_batch(["abc"]) == [[3, 1]]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('[{"funder_name": "NSF", "awards": []}]', '[{"funder_name": "NSF", "awards": []}]'),
        (
            '<|message_model|><|content_text|>[{"funder_name": "NSF", "awards": []}]<|end_message|><|content_model_end_sampling|>',
            '[{"funder_name": "NSF", "awards": []}]',
        ),
        (
            '<|message_model|><|content_text|>[{"funder_name": "NSF", "awards": [',
            '[{"funder_name": "NSF", "awards": [',
        ),
        (
            '<|message_model|><|content_thinking|>Analyze funding...<|end_message|><|message_model|><|content_text|>[]<|end_message|><|content_model_end_sampling|>',
            "[]",
        ),
        (
            "<|message_model|><|content_thinking|>Truncated inside thinking without end",
            "",
        ),
        (
            '<|message_model|><|content_text|>[{"funder_name": "Foo <|end_message|> Bar", "awards": []}]<|end_message|>',
            '[{"funder_name": "Foo <|end_message|> Bar", "awards": []}]',
        ),
        (
            "[]<|end_message|><|content_model_end_sampling|>",
            "[]",
        ),
    ],
)
def test_strip_inkling_envelope_handles_complete_truncated_thinking_and_literals(raw, expected):
    stripped = strip_inkling_envelope(raw)
    assert stripped == expected
    assert strip_inkling_envelope(stripped) == expected
