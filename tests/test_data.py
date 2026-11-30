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


def test_irr_val_removes_answering_tools_and_leaves_other_splits_alone() -> None:
    train_t, test_t, val_t = _names("train", 4), _names("test", 1), _names("val", 4)
    rows = [
        _row("q1", [train_t[0]], [train_t[0]]),
        _row("q4", [val_t[0]], [val_t[0]]),  # fc_val (and nothing left once removed)
        _row("v1", [val_t[1], train_t[1]], [val_t[1]], origin="distilabel"),  # irr_val
        _row("v2", [val_t[2], val_t[3]], [val_t[2]], origin="distilabel"),  # irr_val
        _row("v3", [val_t[1], test_t[0]], [val_t[1]], origin="distilabel"),  # test distractor
        _row("Q1", [val_t[2], train_t[2]], [val_t[2]], origin="distilabel"),  # query in train
    ]
    base = split_rows(rows, n_test=10, n_val=10, n_irr_val=0, validate=self_check)
    res = split_rows(rows, n_test=10, n_val=10, validate=self_check)
    for a, b in [(base.train, res.train), (base.val, res.val), (base.test, res.test)]:
        assert [x.model_dump() for x in a] == [x.model_dump() for x in b]
    by_q = {s.messages[0].content: s for s in res.irr_val}
    assert sorted(by_q) == ["v1", "v2"]
    v1 = by_q["v1"]
    assert [t.name for t in v1.tools or []] == [train_t[1]]
    assert v1.reference == {"calls": [], "order_sensitive": False}
    assert v1.suite == "irr_val" and v1.meta["removed"] == [val_t[1]]
    assert self_check(v1) is None


def test_abstain_fraction_bypasses_the_passrate_filter(tmp_path: Any) -> None:
    from clpg.training.grpo import TrainConfig, load_prompts

    def sample(i: int, kind: str) -> Sample:
        return Sample(
            id=f"s{i}",
            suite="fc_train",
            task=Task.toolcall,
            messages=[Message(role="user", content=f"q{i}")],
            reference={"calls": [], "order_sensitive": False},
            meta={"kind": kind},
        )

    rows = [sample(i, "irrelevance" if i % 10 == 0 else "calls") for i in range(200)]
    (tmp_path / "train").mkdir()
    (tmp_path / "train/fc_train.jsonl").write_text(
        "".join(s.model_dump_json() + "\n" for s in rows)
    )
    # pass rates: every abstention prompt solved 8/8 (filtered out), every call prompt 4/8
    (tmp_path / "pr.jsonl").write_text(
        "".join(
            json.dumps({"id": s.id, "passed": 8 if s.meta["kind"] == "irrelevance" else 4, "k": 8})
            + "\n"
            for s in rows
        )
    )

    class Tok:
        def apply_chat_template(self, conversation: Any, **kw: Any) -> str:
            return conversation[-1]["content"]

        def __call__(self, text: str, add_special_tokens: bool = False) -> Any:
            return type("E", (), {"input_ids": text.split()})()

    def kinds(frac: float) -> dict[str, int]:
        cfg = TrainConfig(
            name="t",
            model="qwen3-0.6b",
            passrate_file="pr.jsonl",
            n_prompts=100,
            abstain_fraction=frac,
        )
        got, _ = load_prompts(cfg, tmp_path, Tok())
        out: dict[str, int] = {}
        for s in got:
            out[s.meta["kind"]] = out.get(s.meta["kind"], 0) + 1
        return out

    assert kinds(0.0) == {"calls": 100}  # round 1: the filter leaves no abstention prompts
    assert kinds(0.1) == {"calls": 90, "irrelevance": 10}


def test_select_checkpoint_guard() -> None:
    from clpg.inference.offline import select_checkpoint

    def pt(step: int, fc: float, irr: float) -> dict[str, Any]:
        return {"step": step, "fc_val": fc, "irr_val": irr, "n": {"fc_val": 500, "irr_val": 500}}

    curve = [pt(0, 0.70, 0.90), pt(25, 0.80, 0.89), pt(50, 0.85, 0.40), pt(75, 0.80, 0.95)]
    assert select_checkpoint(curve, "fc_val")["best"]["step"] == 50  # unguarded: round 1 rule
    sel = select_checkpoint(curve, "fc_val", ["irr_val"])
    assert sel["guard"]["rejected_steps"] == [50]
    assert sel["best"]["step"] == 25  # tie with 75 goes to the earlier step
    worse = [pt(0, 0.70, 0.90), pt(25, 0.90, 0.10)]
    assert select_checkpoint(worse, "fc_val", ["irr_val"])["best"]["step"] == 0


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
