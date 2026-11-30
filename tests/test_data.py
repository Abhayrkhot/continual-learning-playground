import json
from typing import Any

from clpg.data.apigen import split_rows, tool_split
from clpg.data.build import reference_answer, self_check
from clpg.data.reference import calls_to_reference
from clpg.data.tools import any_tool_to_spec, bfcl_function_to_spec, xlam_tool_to_spec
from clpg.prompts import MATH_SUFFIX, render
from clpg.schemas.core import Message, Sample, Task, ToolSpec


def test_xlam_types_required_and_defaults() -> None:
    spec = xlam_tool_to_spec(
        {
            "name": "search",
            "description": "d",
            "parameters": {
                "q": {"type": "str", "description": "query"},
                "limit": {"type": "int, optional", "default": 10},
                "ids": {"type": "List[int]"},
                "pts": {"type": "List[Tuple[float, float]]"},
                "rate": {"type": "Union[int, float]"},
                "lang": {"type": "str, optional, default='en'"},
            },
        }
    )
    props = spec.parameters["properties"]
    assert spec.parameters["required"] == ["q", "ids", "pts", "rate"]
    assert props["limit"] == {"type": "integer", "default": 10}
    assert props["ids"] == {"type": "array", "items": {"type": "integer"}}
    assert props["pts"]["items"] == {"type": "array", "items": {"type": "number"}}
    assert props["rate"] == {"type": "number"}
    assert props["lang"]["default"] == "en"


def test_bfcl_types_and_overrides() -> None:
    spec, ov = bfcl_function_to_spec(
        {
            "name": "f",
            "parameters": {
                "type": "dict",
                "properties": {
                    "x": {"type": "float"},
                    "p": {"type": "tuple", "items": {"type": "integer"}},
                    "a": {"type": "any"},
                },
                "required": ["x"],
            },
        }
    )
    assert spec.parameters["type"] == "object"
    assert spec.parameters["properties"]["x"]["type"] == "number"
    assert spec.parameters["properties"]["p"]["type"] == "array"
    assert ov == {"f.x": "float", "f.p": "tuple", "f.a": "any"}


def test_openai_shape_detected() -> None:
    spec = any_tool_to_spec(
        {
            "type": "function",
            "function": {
                "name": "g",
                "parameters": {"type": "object", "properties": {"a": {"type": "string"}}},
            },
        }
    )
    assert spec.name == "g" and spec.parameters["required"] == []


def test_reference_defaults_make_omission_equivalent() -> None:
    spec = ToolSpec(
        name="f",
        parameters={
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                "n": {"type": "integer", "default": 5},
                "m": {"type": "integer", "default": 1},
                "o": {"type": "object"},
            },
            "required": ["a"],
        },
    )
    r = calls_to_reference([{"name": "f", "arguments": {"a": "x", "n": 5, "o": {"k": 1}}}], [spec])
    args = r["calls"][0]["f"]
    assert args["n"] == [5, ""]
    assert args["m"] == ["", 1]
    assert args["o"] == [{"k": [1]}]


def _row(query: str, tools: list[str], calls: list[str], origin: str = "xLAM") -> dict[str, Any]:
    return {
        "query": query,
        "origin": origin,
        "tools": json.dumps(
            [{"name": t, "description": "", "parameters": {"x": {"type": "int"}}} for t in tools]
        ),
        "answers": json.dumps([{"name": c, "arguments": {"x": 1}} for c in calls]),
    }


def _names(split: str, n: int) -> list[str]:
    out, i = [], 0
    while len(out) < n:
        if tool_split(f"tool{i}") == split:
            out.append(f"tool{i}")
        i += 1
    return out


def test_split_by_tool_never_leaks() -> None:
    train_t, test_t, val_t = _names("train", 6), _names("test", 3), _names("val", 3)
    rows = [
        _row("q1", [train_t[0], train_t[1]], [train_t[0]]),
        _row("q2", [test_t[0], train_t[2]], [test_t[0]]),  # test (distractor is a train tool)
        _row("q3", [train_t[3], test_t[1]], [train_t[3]]),  # lists a test tool: dropped
        _row("q4", [val_t[0]], [val_t[0]]),
        _row("q5", [test_t[2]], [test_t[2]], origin="distilabel"),  # eval only from xLAM
        _row("Q2 ", [train_t[4]], [train_t[4]]),  # same query as an eval row: dropped
    ]
    res = split_rows(rows, n_test=10, n_val=10, validate=self_check)
    assert [s.messages[0].content for s in res.test] == ["q2"]
    assert [s.messages[0].content for s in res.val] == ["q4"]
    assert [s.messages[0].content for s in res.train] == ["q1"]
    assert res.dropped["mixes_held_out_tools"] == 2
    assert res.dropped["train_query_in_eval"] == 1


def test_reference_answer_roundtrip() -> None:
    s = Sample(
        id="x",
        suite="s",
        task=Task.toolcall,
        messages=[Message(role="user", content="q")],
        tools=[
            ToolSpec(
                name="f",
                parameters={
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
                    "required": ["a"],
                },
            )
        ],
        reference={"calls": [{"f": {"a": [1, ""], "b": ["", "z"]}}], "order_sensitive": False},
    )
    calls = reference_answer(s)
    assert calls[0].arguments == {"a": 1}  # required stays even though "" is listed
    assert self_check(s) is None


class FakeTokenizer:
    def __init__(self) -> None:
        self.seen: dict[str, Any] = {}

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> str:
        self.seen = {"conversation": conversation, **kwargs}
        return json.dumps(self.seen, sort_keys=True)


def test_render_passes_tools_and_math_suffix() -> None:
    tok = FakeTokenizer()
    s = Sample(
        id="m",
        suite="gsm8k_test",
        task=Task.math,
        messages=[Message(role="user", content="2+2?")],
        reference={"answer": "4"},
    )
    render(s, tok)
    assert tok.seen["conversation"][-1]["content"].endswith(MATH_SUFFIX)
    assert tok.seen["tools"] is None and tok.seen["add_generation_prompt"] is True
    t = Sample(
        id="t",
        suite="x",
        task=Task.toolcall,
        messages=[Message(role="user", content="q")],
        tools=[ToolSpec(name="f")],
        reference={"calls": []},
    )
    render(t, tok, {"enable_thinking": False})
    assert tok.seen["tools"][0]["function"]["name"] == "f"
    assert tok.seen["enable_thinking"] is False


def test_truncate_after_and_last_checkpoint(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from clpg.training.grpo import last_checkpoint_step, truncate_after

    log = tmp_path / "metrics.jsonl"
    log.write_text("".join(json.dumps({"step": s}) + "\n" for s in [1, 2, 3, 3, 4]))
    truncate_after(log, 3)
    assert [json.loads(x)["step"] for x in log.read_text().splitlines()] == [1, 2, 3, 3]
    for step, complete in ((25, True), (50, True), (75, False)):
        d = tmp_path / "checkpoints" / f"checkpoint-{step}"
        d.mkdir(parents=True)
        if complete:
            (d / "trainer_state.json").write_text("{}")
    assert last_checkpoint_step(tmp_path) == 50  # 75 was not fully written
