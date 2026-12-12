from typing import Sequence

import pytest

from funding_entity_extractor.models import (
    ChatPrompt,
    ParsedStatement,
    RawGeneration,
    TokenPrompt,
    extract_eval_funders,
    parse_funders_dicts,
    parse_funders_json,
)
from funding_entity_extractor.planner import (
    StatementCache,
    WindowLimits,
    WindowPlanner,
    check_budget_or_max_tokens,
    finalize_window_outputs,
    normalize_row_statements,
)
from funding_entity_extractor.profiles import AssistantPrefillMode, TokenBudget
from funding_entity_extractor.schema import TextFieldMode
from funding_entity_extractor.tokenization import InklingPromptEncoder


class _LengthProportionalBpe:
    """Offline BPE returning one ordinary token per character for predictable token lengths."""

    def encode_ordinary_batch(self, texts: Sequence[str]) -> list[list[int]]:
        return [[10 + (ord(ch) % 100) for ch in text] for text in texts]


def _make_encoder(
    prefill: AssistantPrefillMode = AssistantPrefillMode.DIRECT_TEXT,
) -> InklingPromptEncoder:
    return InklingPromptEncoder(
        _LengthProportionalBpe(),
        prefill_mode=prefill,
        verify_prefix=False,
    )


def test_parse_funders_dicts_coercion_and_strict_rfc8259():
    raw_strict = (
        '[{"funder_name": "NSF", "awards": '
        '[{"award_ids": ["DMS-1"], "funding_scheme": [], "award_title": []}]}]'
    )
    dicts, err, strict_ok = parse_funders_dicts(raw_strict)
    assert err is None
    assert strict_ok is True
    assert dicts == [
        {
            "funder_name": "NSF",
            "awards": [{"award_ids": ["DMS-1"], "funding_scheme": [], "award_title": []}],
        }
    ]

    raw_numeric = (
        '[{"funder_name": 42, "extra_ignored": 1, "awards": '
        '[{"award_ids": [12345, 67.5, null, "R01"], "funding_scheme": [99, null], "award_title": [101]}]}]'
    )
    dicts, err, strict_ok = parse_funders_dicts(raw_numeric)
    assert err is None
    assert strict_ok is False
    assert dicts == [
        {
            "funder_name": "42",
            "awards": [
                {
                    "award_ids": ["12345", "67.5", "R01"],
                    "funding_scheme": ["99"],
                    "award_title": ["101"],
                }
            ],
        }
    ]

    funders, json_err = parse_funders_json(raw_numeric)
    assert json_err is None
    assert funders is not None
    assert funders[0].funder_name == "42"
    assert funders[0].awards[0].award_ids == ["12345", "67.5", "R01"]

    for bad_raw in (
        '[{"funder_name": true, "awards": []}]',
        '[{"funder_name": "NSF", "awards": [{"award_ids": [false]}]}]',
        '[{"funder_name": "NSF", "awards": [{"award_ids": [{}]}]}]',
        '[{"funder_name": "NSF", "awards": [{"award_ids": [["nested"]]}]}]',
        '[{"funder_name": "NSF", "awards": [{"award_ids": [NaN]}]}]',
        '[{"funder_name": "NSF", "awards": [{"award_ids": [Infinity]}]}]',
    ):
        res, bad_err, bad_strict = parse_funders_dicts(bad_raw)
        assert res is None
        assert bad_err is not None and bad_err.startswith("ParseError:")
        assert bad_strict is False

    _, trunc_err, _ = parse_funders_dicts('[{"funder_name": "NSF"', stop_reason="length")
    assert trunc_err is not None and trunc_err.startswith("ParseError: truncated at max_tokens:")

    _, loop_err, _ = parse_funders_dicts('[{"funder_name": "NSF"', stop_reason="loop_guard")
    assert loop_err is not None and loop_err.startswith("ParseError: aborted by loop guard:")

    env_raw = '<|message_model|><|content_text|>[]<|end_message|><|content_model_end_sampling|>'
    env_dicts, env_err, env_strict = parse_funders_dicts(env_raw, strip_inkling_envelope=True)
    assert env_err is None
    assert env_dicts == []
    assert env_strict is True


def test_extract_eval_funders_matches_funding_reward_semantics():
    funders, ok = extract_eval_funders("[]")
    assert ok is True
    assert funders == []

    wrapped = 'Here is the JSON:\n```json\n{"funders": [{"funder_name": 100, "awards": [{"award_ids": [12, "", null]}]}]}\n```'
    funders, ok = extract_eval_funders(wrapped)
    assert ok is True
    assert funders == [
        {
            "funder_name": "100",
            "awards": [{"award_ids": ["12"], "funding_scheme": [], "award_title": []}],
        }
    ]

    single = '{"funder_name": "NIH", "award_ids": "R01-123"}'
    funders, ok = extract_eval_funders(single)
    assert ok is True
    assert funders == [
        {
            "funder_name": "NIH",
            "awards": [{"award_ids": ["R01-123"], "funding_scheme": [], "award_title": []}],
        }
    ]

    bad_funders, bad_ok = extract_eval_funders("truncated [")
    assert bad_ok is False
    assert bad_funders == []


def test_statement_cache_lru_and_transient_error_exclusion():
    cache = StatementCache(max_entries=2)
    ok_a = ParsedStatement(
        funders_dicts=[],
        raw_text="[]",
        error=None,
        stop_reason="stop",
        latency_ms=12.5,
        prompt_tokens=150,
        completion_tokens=1,
        strict_json_ok=True,
        cacheable=True,
    )
    ok_b = ParsedStatement(
        funders_dicts=[{"funder_name": "NSF", "awards": []}],
        raw_text='[{"funder_name":"NSF","awards":[]}]',
        error=None,
        stop_reason="stop",
        latency_ms=20.0,
        prompt_tokens=160,
        completion_tokens=9,
        strict_json_ok=True,
        cacheable=True,
    )
    ok_c = ParsedStatement(
        funders_dicts=[],
        raw_text="[]",
        error=None,
        stop_reason="stop",
        latency_ms=5.0,
        prompt_tokens=140,
        completion_tokens=1,
        strict_json_ok=True,
        cacheable=True,
    )
    transient_err = ParsedStatement(
        funders_dicts=None,
        raw_text="",
        error="HTTPError: 503 overloaded",
        stop_reason="error",
        latency_ms=50.0,
        prompt_tokens=0,
        completion_tokens=0,
        strict_json_ok=False,
        cacheable=False,
    )

    cache.put_if_cacheable("err_stmt", transient_err)
    assert cache.get("err_stmt") is None
    assert len(cache) == 0

    cache.put_if_cacheable("A", ok_a)
    cache.put_if_cacheable("B", ok_b)
    hit_a = cache.get("A")
    assert hit_a is not None and hit_a.latency_ms == 0.0

    cache.put_if_cacheable("C", ok_c)
    assert cache.get("A") is not None
    assert cache.get("B") is None
    assert cache.get("C") is not None


def test_check_budget_or_max_tokens_clamping_and_rejection():
    budget = TokenBudget(
        max_model_len=1000,
        max_output_tokens=400,
        min_output_reserve=200,
        max_input_chars=50,
    )
    max_toks, err = check_budget_or_max_tokens("x" * 51, 200, budget)
    assert max_toks is None
    assert err == "InputTooLong: 51 chars > 50"

    max_toks, err = check_budget_or_max_tokens("short", 801, budget)
    assert max_toks is None
    assert err is not None and err.startswith("InputTooLong: 801 prompt tokens > 800")

    max_toks, err = check_budget_or_max_tokens("short", 750, budget)
    assert err is None
    assert max_toks == 250

    max_toks, err = check_budget_or_max_tokens("short", 300, budget)
    assert err is None
    assert max_toks == 400


def test_normalize_row_statements_scalar_vs_list():
    scalar_row = {"funding_statement": "Supported by NSF."}
    assert normalize_row_statements(
        scalar_row,
        text_field="funding_statement",
        mode=TextFieldMode.SCALAR_STRING,
    ) == ["Supported by NSF."]

    assert normalize_row_statements(
        {"funding_statement": ""},
        text_field="funding_statement",
        mode=TextFieldMode.SCALAR_STRING,
    ) == []

    with pytest.raises(TypeError):
        normalize_row_statements(
            scalar_row,
            text_field="funding_statement",
            mode=TextFieldMode.LIST_OF_STRINGS,
        )

    list_row = {"predicted_statements": ["S1", "S2"]}
    assert normalize_row_statements(
        list_row,
        text_field="predicted_statements",
        mode=TextFieldMode.LIST_OF_STRINGS,
    ) == ["S1", "S2"]


def test_window_planner_token_dedup_ljf_clamping_and_scatter_order():
    budget = TokenBudget(max_model_len=300, max_output_tokens=100, min_output_reserve=50)
    limits = WindowLimits(
        max_rows=10,
        max_unique_statements=10,
        max_prompt_tokens=10_000,
        long_context_token_threshold=200,
        enable_ljf_sort=True,
    )
    cache = StatementCache(max_entries=100)
    encoder = _make_encoder()
    planner = WindowPlanner(
        budget=budget,
        limits=limits,
        temperature=0.0,
        token_encoder=encoder,
        cache=cache,
    )

    short_stmt = "short"
    medium_stmt = "m" * 30
    long_stmt = "L" * 80
    too_long_stmt = "X" * 150

    rows = [
        {"arxiv_id": "p0", "row_idx": 0, "predicted_statements": [short_stmt, medium_stmt]},
        {"arxiv_id": "p1", "row_idx": 1, "predicted_statements": [long_stmt, short_stmt]},
        {"arxiv_id": "p2", "row_idx": 2, "predicted_statements": [too_long_stmt]},
    ]
    windows = list(
        planner.plan_rows(
            iter(rows),
            text_field="predicted_statements",
            mode=TextFieldMode.LIST_OF_STRINGS,
        )
    )
    assert len(windows) == 1
    win = windows[0]
    assert win.total_statements == 5
    assert win.within_window_dedup_hits == 1
    assert win.rejected_too_long == 1
    assert win.cache_hits == 0
    assert (
        len(win.batch.requests)
        + win.cache_hits
        + win.within_window_dedup_hits
        + win.rejected_too_long
        == win.total_statements
    )

    reqs = win.batch.requests
    assert [r.statement for r in reqs] == [long_stmt, medium_stmt, short_stmt]
    assert [r.unique_idx for r in reqs] == [0, 1, 2]
    assert all(isinstance(r.prompt, TokenPrompt) for r in reqs)
    assert reqs[0].prompt_token_count == 220
    assert reqs[0].max_tokens == 80
    assert reqs[0].is_long_context is True
    assert reqs[1].max_tokens == 100
    assert reqs[1].is_long_context is False

    generations = [
        RawGeneration(
            unique_idx=0,
            raw_text='<|message_model|><|content_text|>[{"funder_name": "LONG", "awards": []}]<|end_message|>',
            error=None,
            stop_reason="stop",
            latency_ms=30.0,
            prompt_tokens=220,
            completion_tokens=10,
        ),
        RawGeneration(
            unique_idx=1,
            raw_text='[{"funder_name": "MED", "awards": []}]',
            error=None,
            stop_reason="stop",
            latency_ms=15.0,
            prompt_tokens=170,
            completion_tokens=9,
        ),
        RawGeneration(
            unique_idx=2,
            raw_text='[{"funder_name": "SHORT", "awards": []}]',
            error=None,
            stop_reason="stop",
            latency_ms=5.0,
            prompt_tokens=145,
            completion_tokens=9,
        ),
    ]
    out_rows, flat_parsed = finalize_window_outputs(
        win,
        generations,
        strip_inkling_envelope=True,
        cache=cache,
    )
    assert [r["arxiv_id"] for r in out_rows] == ["p0", "p1", "p2"]
    assert [f[0]["funder_name"] for f in out_rows[0]["extracted_funders"]] == ["SHORT", "MED"]
    assert [f[0]["funder_name"] for f in out_rows[1]["extracted_funders"]] == ["LONG", "SHORT"]
    assert out_rows[0]["extraction_latency_ms"] == [5.0, 15.0]
    assert out_rows[1]["extraction_latency_ms"] == [30.0, 0.0]
    assert out_rows[2]["extracted_funders"] == [None]
    assert out_rows[2]["extraction_error"][0].startswith("InputTooLong:")
    assert len(flat_parsed) == 5

    win2_list = list(
        planner.plan_rows(
            iter([{"arxiv_id": "p3", "row_idx": 3, "predicted_statements": [short_stmt, long_stmt]}]),
            text_field="predicted_statements",
            mode=TextFieldMode.LIST_OF_STRINGS,
            start_window_seq=1,
        )
    )
    assert len(win2_list) == 1
    assert win2_list[0].window_seq == 1
    assert win2_list[0].cache_hits == 2
    assert len(win2_list[0].batch.requests) == 0


def test_window_planner_disables_dedup_when_temperature_nonzero():
    budget = TokenBudget(max_model_len=1000, max_output_tokens=200, min_output_reserve=50)
    cache = StatementCache(max_entries=100)
    planner = WindowPlanner(
        budget=budget,
        temperature=0.7,
        token_encoder=_make_encoder(),
        cache=cache,
    )
    assert planner.dedup_active is False

    planned = planner.plan_flat_statements(["same", "same", "same"])
    assert len(planned.batch.requests) == 3
    assert planned.within_window_dedup_hits == 0

    gens = [
        RawGeneration(i, "[]", None, "stop", 4.0, 144, 1)
        for i in range(3)
    ]
    _, flat = finalize_window_outputs(planned, gens, strip_inkling_envelope=False, cache=cache)
    assert len(flat) == 3
    assert len(cache) == 0


def test_window_planner_chat_prompt_mode_and_window_ceilings():
    budget = TokenBudget(
        max_model_len=8192,
        max_output_tokens=512,
        min_output_reserve=128,
        max_input_chars=100,
    )
    limits = WindowLimits(max_rows=2, max_unique_statements=10, max_prompt_tokens=10_000)
    planner = WindowPlanner(
        budget=budget,
        limits=limits,
        temperature=0.0,
        token_encoder=None,
        chat_template_kwargs={"reasoning_effort": "none"},
    )
    rows = [
        {"id": i, "funding_statement": f"Funded by agency {i}."}
        for i in range(5)
    ]
    windows = list(
        planner.plan_rows(
            iter(rows),
            text_field="funding_statement",
            mode=TextFieldMode.SCALAR_STRING,
        )
    )
    assert [len(w.rows) for w in windows] == [2, 2, 1]
    assert [w.window_seq for w in windows] == [0, 1, 2]
    req = windows[0].batch.requests[0]
    assert isinstance(req.prompt, ChatPrompt)
    assert req.prompt.chat_template_kwargs_dict() == {"reasoning_effort": "none"}
    assert len(req.prompt.messages) == 2
    assert req.prompt.messages[0]["role"] == "system"


def test_window_planner_token_ceiling_and_flat_batch_no_split():
    budget = TokenBudget(max_model_len=2000, max_output_tokens=200, min_output_reserve=50)
    limits = WindowLimits(max_rows=100, max_unique_statements=100, max_prompt_tokens=320)
    planner = WindowPlanner(
        budget=budget,
        limits=limits,
        temperature=0.0,
        token_encoder=_make_encoder(),
    )
    rows = [
        {"id": i, "funding_statement": f"S{i:02d}" + ("a" * 17)}
        for i in range(5)
    ]
    windows = list(
        planner.plan_rows(
            iter(rows),
            text_field="funding_statement",
            mode=TextFieldMode.SCALAR_STRING,
        )
    )
    assert [len(w.rows) for w in windows] == [2, 2, 1]

    flat_win = planner.plan_flat_statements([f"stmt-{i}" for i in range(10)])
    assert len(flat_win.rows) == 10
    assert len(flat_win.batch.requests) == 10


def test_finalize_window_outputs_handles_transient_error_and_loop_guard():
    budget = TokenBudget(max_model_len=1000, max_output_tokens=200, min_output_reserve=50)
    cache = StatementCache(max_entries=10)
    planner = WindowPlanner(budget=budget, token_encoder=_make_encoder(), cache=cache)
    planned = planner.plan_flat_statements(["s_err", "s_loop"])

    gens = [
        RawGeneration(req.unique_idx, "", "HTTPError: timeout", "error", 100.0, 145, 0)
        if req.statement == "s_err"
        else RawGeneration(req.unique_idx, "[]", None, "loop_guard", 200.0, 146, 200)
        for req in planned.batch.requests
    ]
    _, flat = finalize_window_outputs(planned, gens, strip_inkling_envelope=False, cache=cache)
    assert flat[0].funders_dicts is None
    assert flat[0].error == "HTTPError: timeout"
    assert flat[1].funders_dicts is None
    assert flat[1].error is not None and "LoopGuardError" in flat[1].error
    assert len(cache) == 0
    assert flat[0].to_public().funders is None
