from typing import Any

import pytest

from clpg.schemas.core import FailureKind, Message, Sample, Task, ToolCall, ToolSpec
from clpg.scoring.math import extract_answer, score_math
from clpg.scoring.parse import parse_tool_calls
from clpg.scoring.registry import is_canonical_format, score_sample
from clpg.scoring.toolcall import score_calls, standardize

WEATHER = ToolSpec(
    name="get_weather",
    parameters={
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "unit": {"type": "string", "enum": ["c", "f"]},
            "lat": {"type": "number"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "opts": {"type": "object"},
            "flag": {"type": "boolean"},
        },
        "required": ["city"],
    },
)
TIME = ToolSpec(
    name="get_time",
    parameters={"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]},
)


def ref(*calls: dict[str, Any]) -> dict[str, Any]:
    return {"calls": list(calls), "order_sensitive": False}


def call(name: str, **args: Any) -> ToolCall:
    return ToolCall(name=name, arguments=args)


# --- parser ------------------------------------------------------------------------------------


def test_parse_hermes_blocks() -> None:
    text = (
        '<tool_call>\n{"name": "a", "arguments": {"x": 1}}\n</tool_call>\n'
        '<tool_call>\n{"name": "b", "arguments": {}}\n</tool_call>'
    )
    p = parse_tool_calls(text)
    assert p.error is None and p.canonical
    assert [c.name for c in p.calls] == ["a", "b"]
    assert p.calls[0].arguments == {"x": 1}


def test_parse_unclosed_final_block_and_think() -> None:
    p = parse_tool_calls('<think>hmm</think><tool_call>{"name": "a", "arguments": {"x": 2}}')
    assert p.error is None and p.calls[0].arguments == {"x": 2}


def test_parse_arguments_as_string_and_parameters_key() -> None:
    p = parse_tool_calls('{"name": "a", "parameters": "{\\"x\\": 3}"}')
    assert not p.canonical and p.calls[0].arguments == {"x": 3}


def test_parse_list_and_fence_and_trailing_comma() -> None:
    p = parse_tool_calls('```json\n[{"name": "a", "arguments": {"x": 1,}}]\n```')
    assert p.error is None and p.calls[0].arguments == {"x": 1}


def test_parse_errors_and_plain_text() -> None:
    assert parse_tool_calls("<tool_call>{not json}</tool_call>").error
    assert parse_tool_calls('{"foo": 1}').error == "JSON is not a tool call"
    p = parse_tool_calls("I cannot help with that.")
    assert p.error is None and p.calls == []


# --- checker -----------------------------------------------------------------------------------


def test_standardize_matches_bfcl() -> None:
    assert standardize("New York, NY") == standardize("new_york ny") == "newyorkny"
    assert standardize("it's") == 'it"s'


def test_exact_match_and_string_normalization() -> None:
    r = ref({"get_weather": {"city": ["San Francisco"], "unit": ["c", ""]}})
    assert score_calls([call("get_weather", city="san-francisco")], r, [WEATHER]).correct
    assert score_calls([call("get_weather", city="SF", unit="c")], r, [WEATHER]).failure.kind == (
        FailureKind.wrong_arg_value
    )


@pytest.mark.parametrize(
    ("args", "kind"),
    [
        ({}, FailureKind.missing_required_arg),
        ({"city": "Paris", "zzz": 1}, FailureKind.unexpected_arg),
        ({"city": "Paris", "days": "3"}, FailureKind.wrong_arg_type),
        ({"city": "Paris", "days": True}, FailureKind.wrong_arg_type),
        ({"city": "Paris", "days": 3.0}, FailureKind.wrong_arg_type),
        ({"city": "Paris", "tags": ["a", 1]}, FailureKind.wrong_arg_type),
        ({"city": "Paris", "days": 4}, FailureKind.wrong_arg_value),
    ],
)
def test_failure_kinds(args: dict[str, Any], kind: FailureKind) -> None:
    r = ref({"get_weather": {"city": ["Paris"], "days": [3, ""], "tags": [["a", "b"], ""]}})
    res = score_calls([ToolCall(name="get_weather", arguments=args)], r, [WEATHER])
    assert not res.correct
    assert res.failure is not None and res.failure.kind == kind


def test_int_accepted_for_number_but_not_bool() -> None:
    r = ref({"get_weather": {"city": ["x"], "lat": [5.0]}})
    assert score_calls([call("get_weather", city="x", lat=5)], r, [WEATHER]).correct
    r2 = ref({"get_weather": {"city": ["x"], "flag": [True]}})
    assert not score_calls([call("get_weather", city="x", flag=1)], r2, [WEATHER]).correct
    assert score_calls([call("get_weather", city="x", flag=True)], r2, [WEATHER]).correct


def test_answer_requires_param_schema_does_not() -> None:
    r = ref({"get_weather": {"city": ["x"], "days": [3]}})
    res = score_calls([call("get_weather", city="x")], r, [WEATHER])
    assert res.failure is not None and res.failure.kind == FailureKind.missing_required_arg
    assert res.failure.detail == "required by the answer"


def test_dict_and_nested_list_values() -> None:
    r = ref({"get_weather": {"city": ["x"], "opts": [{"mode": ["fast", ""], "n": [1]}]}})
    assert score_calls([call("get_weather", city="x", opts={"n": 1})], r, [WEATHER]).correct
    assert score_calls(
        [call("get_weather", city="x", opts={"n": 1, "mode": "FAST"})], r, [WEATHER]
    ).correct
    assert not score_calls([call("get_weather", city="x", opts={"n": 2})], r, [WEATHER]).correct
    assert not score_calls(
        [call("get_weather", city="x", opts={"n": 1, "extra": 0})], r, [WEATHER]
    ).correct


def test_parallel_order_insensitive_and_counts() -> None:
    r = ref({"get_time": {"tz": ["UTC"]}}, {"get_weather": {"city": ["Oslo"]}})
    tools = [WEATHER, TIME]
    both = [call("get_weather", city="Oslo"), call("get_time", tz="UTC")]
    assert score_calls(both, r, tools).correct
    one = score_calls([call("get_time", tz="UTC")], r, tools)
    assert one.failure is not None and one.failure.kind == FailureKind.wrong_count
    assert one.score == pytest.approx(0.5)
    extra = score_calls([*both, call("get_time", tz="UTC")], r, tools)
    assert not extra.correct and extra.failure is not None
    assert extra.failure.kind == FailureKind.wrong_count


def test_same_function_twice() -> None:
    r = ref({"get_time": {"tz": ["UTC"]}}, {"get_time": {"tz": ["PST"]}})
    res = score_calls([call("get_time", tz="PST"), call("get_time", tz="UTC")], r, [TIME])
    assert res.correct


def test_function_name_failures() -> None:
    r = ref({"get_time": {"tz": ["UTC"]}})
    tools = [WEATHER, TIME]
    wrong = score_calls([call("get_weather", city="x")], r, tools)
    assert wrong.failure is not None and wrong.failure.kind == FailureKind.wrong_function
    made_up = score_calls([call("get_clock", tz="UTC")], r, tools)
    assert made_up.failure is not None
    assert made_up.failure.kind == FailureKind.hallucinated_function


def test_irrelevance() -> None:
    assert score_calls([], ref(), [TIME]).correct
    res = score_calls([call("get_time", tz="UTC")], ref(), [TIME])
    assert res.failure is not None and res.failure.kind == FailureKind.unexpected_call
    res = score_calls([], ref({"get_time": {"tz": ["UTC"]}}), [TIME])
    assert res.failure is not None and res.failure.kind == FailureKind.no_call


def test_type_overrides_tuple_and_any() -> None:
    spec = ToolSpec(
        name="f",
        parameters={
            "type": "object",
            "properties": {"pt": {"type": "array"}, "x": {"type": "string"}},
            "required": [],
        },
    )
    r = ref({"f": {"pt": [[1, 2]], "x": [5]}})
    assert score_calls(
        [call("f", pt=[1, 2], x=5)], r, [spec], {"f.pt": "tuple", "f.x": "any"}
    ).correct
    assert not score_calls([call("f", pt=[1, 2], x=5)], r, [spec]).correct


# --- registry / math ---------------------------------------------------------------------------


def _tool_sample(calls: list[dict[str, Any]]) -> Sample:
    return Sample(
        id="t",
        suite="s",
        task=Task.toolcall,
        messages=[Message(role="user", content="q")],
        tools=[TIME],
        reference=ref(*calls),
    )


def test_score_sample_truncation_and_parse_error() -> None:
    s = _tool_sample([{"get_time": {"tz": ["UTC"]}}])
    ok = '<tool_call>{"name": "get_time", "arguments": {"tz": "UTC"}}</tool_call>'
    assert score_sample(s, ok).correct
    assert score_sample(s, ok, finish_reason="length").correct
    bad = score_sample(s, "<tool_call>{", finish_reason="length")
    assert bad.failure is not None and bad.failure.kind == FailureKind.truncated
    bad = score_sample(s, "<tool_call>{")
    assert bad.failure is not None and bad.failure.kind == FailureKind.parse_error
    assert is_canonical_format(s, ok)
    assert not is_canonical_format(s, '{"name": "get_time", "arguments": {"tz": "UTC"}}')


@pytest.mark.parametrize(
    ("text", "gold", "ok"),
    [
        ("so the total is \\boxed{1,250}", "1250", True),
        ("The answer is 18.", "18", True),
        ("we get 3 then 7", "7", True),
        ("\\boxed{\\frac{1}{2}}", "0.5", True),
        ("\\boxed{12}", "13", False),
        ("\\boxed{\\$42.00}", "42", True),
    ],
)
def test_math(text: str, gold: str, ok: bool) -> None:
    assert score_math(text, gold).correct is ok


def test_math_no_answer() -> None:
    res = score_math("I am not sure.", "3")
    assert res.failure is not None and res.failure.kind == FailureKind.no_answer
    assert extract_answer("x \\boxed{a{b}c} y") == "a{b}c"


def test_stats() -> None:
    from clpg.analysis.stats import mcnemar_exact, paired_bootstrap, wilson

    lo, hi = wilson(81, 100)
    assert 0.72 < lo < 0.81 < hi < 0.88
    a = [False] * 50 + [True] * 50
    b = [True] * 80 + [False] * 20
    mean, lo, hi = paired_bootstrap(a, b, iters=2000)
    assert mean == pytest.approx(0.3)
    assert lo <= mean <= hi
    assert mcnemar_exact(a, a) == 1.0
    assert mcnemar_exact([False] * 20, [True] * 20) < 1e-5


def test_bfcl_nested_float_list_is_strict() -> None:
    """BFCL accepts an int for a float argument, but not ints inside a float array."""
    from clpg.scoring.toolcall import score_calls

    tools = [
        ToolSpec(
            name="avg",
            parameters={
                "type": "object",
                "properties": {
                    "xs": {"type": "array", "items": {"type": "float"}},
                    "w": {"type": "float"},
                },
                "required": ["xs"],
            },
        )
    ]
    ref = {"calls": [{"avg": {"xs": [[1.0, 3.0]], "w": ["", 2.0]}}], "order_sensitive": False}

    def ok(args: dict[str, Any], variables: bool) -> bool:
        return score_calls(
            [ToolCall(name="avg", arguments=args)], ref, tools, variables=variables
        ).correct

    assert ok({"xs": [1.0, 3.0], "w": 2}, True)  # top-level int for float: fine
    assert not ok({"xs": [1, 3]}, True)  # BFCL suites: ints inside a float list fail
    assert ok({"xs": [1, 3]}, False)  # APIGen: numbers are numbers
    optional = {"calls": [{"avg": {"xs": ["", [1.0, 3.0]]}}], "order_sensitive": False}
    assert score_calls(
        [ToolCall(name="avg", arguments={"xs": [1, 3]})], optional, tools, variables=True
    ).correct  # BFCL quirk: a non-list acceptable value first skips the nested check
