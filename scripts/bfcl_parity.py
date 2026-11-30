"""Agreement between our checker and the official BFCL checker (bfcl-eval) on the same outputs.

Outputs come from two sources:
  * synthetic: for every BFCL AST sample, the reference answer plus mutations that should pass
    (string formatting, int for float, optional params filled in) or fail (dropped, retyped,
    changed or extra arguments, renamed functions, missing or duplicated calls);
  * model: decoded calls from real model runs (``--model-outputs``, JSONL with ``id`` and
    ``completion``), parsed with our parser.

Usage (bfcl-eval installed without its heavy model-handler dependencies):
  uv pip install --no-deps --target /cache/bfclref bfcl-eval==2026.3.23
  PYTHONPATH=/cache/bfclref uv run python scripts/bfcl_parity.py [--model-outputs f.jsonl ...]
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from clpg.data.build import read_jsonl, reference_answer
from clpg.schemas.core import Sample
from clpg.scoring.parse import parse_tool_calls
from clpg.scoring.toolcall import OMIT, score_calls


def load_bfcl_checker() -> Any:
    # bfcl_eval.constants.model_config imports every provider SDK; the checker only needs
    # MODEL_CONFIG_MAPPING[model].underscore_to_dot, so stub that module.
    stub = types.ModuleType("bfcl_eval.constants.model_config")

    class _Cfg:
        underscore_to_dot = False

    stub.MODEL_CONFIG_MAPPING = defaultdict(_Cfg)  # type: ignore[attr-defined]
    sys.modules["bfcl_eval.constants.model_config"] = stub
    from bfcl_eval.constants.enums import Language
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

    def check(sample: Sample, output: list[dict[str, Any]]) -> bool:
        res = ast_checker(
            sample.meta["raw_functions"],
            output,
            sample.reference["calls"],
            Language.PYTHON,
            sample.meta["category"],
            "parity",
        )
        return bool(res["valid"])

    return check


def to_bfcl_output(calls: list[Any]) -> list[dict[str, Any]]:
    return [{c.name: dict(c.arguments)} for c in calls]


def mutate(sample: Sample, rng: random.Random) -> list[tuple[str, list[dict[str, Any]]]]:
    base = to_bfcl_output(reference_answer(sample))
    out: list[tuple[str, list[dict[str, Any]]]] = [("reference_min", base)]
    names = [t.name for t in sample.tools or []]

    full = copy.deepcopy(base)
    for i, exp in enumerate(sample.reference["calls"]):
        name, args = next(iter(exp.items()))
        for arg, acc in args.items():
            vals = [a for a in acc if not (isinstance(a, str) and a == OMIT)]
            if vals and arg not in full[i][name]:
                full[i][name][arg] = copy.deepcopy(vals[-1])
    out.append(("reference_full", full))

    def pick(o: list[dict[str, Any]]) -> tuple[int, str, dict[str, Any]] | None:
        idx = [i for i, c in enumerate(o) if next(iter(c.values()))]
        if not idx:
            return None
        i = rng.choice(idx)
        name = next(iter(o[i]))
        return i, name, o[i][name]

    o = copy.deepcopy(full)
    if (p := pick(o)) is not None:
        _, _, args = p
        strs = [k for k, v in args.items() if isinstance(v, str)]
        if strs:
            k = rng.choice(strs)
            args[k] = args[k].upper().replace(" ", "  ") + "."
            out.append(("string_format", o))

    o = copy.deepcopy(full)
    if (p := pick(o)) is not None:
        _, _, args = p
        k = rng.choice(sorted(args))
        del args[k]
        out.append(("drop_arg", o))

    o = copy.deepcopy(full)
    if (p := pick(o)) is not None:
        _, _, args = p
        k = rng.choice(sorted(args))
        v = args[k]
        if isinstance(v, bool):
            args[k] = not v
        elif isinstance(v, int):
            args[k] = v + 1
        elif isinstance(v, float):
            args[k] = v * 1.5 + 1
        elif isinstance(v, str):
            args[k] = v + " zz"
        elif isinstance(v, list):
            args[k] = v[:-1] if v else [1]
        elif isinstance(v, dict):
            args[k] = {**v, "zz": 1}
        out.append(("change_value", o))

    o = copy.deepcopy(full)
    if (p := pick(o)) is not None:
        _, _, args = p
        k = rng.choice(sorted(args))
        v = args[k]
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            args[k] = str(v)
        elif isinstance(v, str):
            args[k] = [v]
        elif isinstance(v, list):
            args[k] = json.dumps(v)
        elif isinstance(v, bool):
            args[k] = int(v)
        out.append(("change_type", o))

    o = copy.deepcopy(full)
    if (p := pick(o)) is not None:
        _, _, args = p
        floats = [k for k, v in args.items() if isinstance(v, float) and v == int(v)]
        if floats:
            k = rng.choice(floats)
            args[k] = int(args[k])
            out.append(("float_as_int", o))

    o = copy.deepcopy(full)
    if (p := pick(o)) is not None:
        _, _, args = p
        flists = [
            k
            for k, v in args.items()
            if isinstance(v, list) and v and all(type(x) is float and x.is_integer() for x in v)
        ]
        if flists:
            k = rng.choice(flists)
            args[k] = [int(x) for x in args[k]]
            out.append(("int_items_in_float_list", o))

    o = copy.deepcopy(full)
    if (p := pick(o)) is not None:
        _, _, args = p
        args["zz_extra"] = 1
        out.append(("extra_arg", o))

    o = copy.deepcopy(base)
    i = rng.randrange(len(o))
    name = next(iter(o[i]))
    others = [n for n in names if n != name]
    o[i] = {(rng.choice(others) if others else name + "_v2"): o[i][name]}
    out.append(("rename_function", o))

    o = copy.deepcopy(base)
    if len(o) > 1:
        o.pop(rng.randrange(len(o)))
        out.append(("drop_call", o))
    o = copy.deepcopy(base)
    o.append(copy.deepcopy(o[0]))
    out.append(("duplicate_call", o))
    if len(base) > 1:
        out.append(("reversed_order", list(reversed(copy.deepcopy(base)))))
    return out


def ours(sample: Sample, output: list[dict[str, Any]]) -> bool:
    from clpg.schemas.core import ToolCall

    calls = [ToolCall(name=next(iter(c)), arguments=next(iter(c.values()))) for c in output]
    res = score_calls(
        calls, sample.reference, sample.tools, sample.meta.get("type_overrides"), variables=True
    )
    return res.correct


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="data/suites/bfcl_ast.jsonl")
    ap.add_argument("--model-outputs", nargs="*", default=[])
    ap.add_argument("--out", default="results/bfcl_parity.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    bfcl = load_bfcl_checker()
    samples = read_jsonl(Path(args.suite))
    by_id = {s.id: s for s in samples}
    rng = random.Random(args.seed)

    stats: dict[str, Counter[str]] = defaultdict(Counter)
    disagreements: list[dict[str, Any]] = []

    def compare(source: str, s: Sample, output: list[dict[str, Any]]) -> None:
        try:
            ref = bfcl(s, output)
        except Exception as e:  # BFCL's checker raises on some malformed outputs
            stats[source]["bfcl_raised"] += 1
            ref = False
            err = f"{type(e).__name__}: {e}"
        else:
            err = None
        mine = ours(s, output)
        stats[source]["n"] += 1
        stats[source]["agree"] += int(mine == ref)
        stats[source]["bfcl_valid"] += int(ref)
        stats[source]["ours_valid"] += int(mine)
        if mine != ref and len(disagreements) < 60:
            disagreements.append(
                {
                    "source": source,
                    "id": s.id,
                    "ours": mine,
                    "bfcl": ref,
                    "bfcl_error": err,
                    "output": output,
                    "reference": s.reference["calls"],
                }
            )

    for s in samples:
        for kind, output in mutate(s, rng):
            compare(f"synthetic:{kind}", s, output)

    for path in args.model_outputs:
        tag = Path(path).stem
        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                s = by_id.get(rec["id"])
                if s is None:
                    continue
                parsed = parse_tool_calls(rec["completion"])
                if parsed.error is not None:
                    continue  # both scorers fail undecodable output before checking
                compare(f"model:{tag}", s, to_bfcl_output(parsed.calls))

    total = Counter[str]()
    for c in stats.values():
        total.update(c)
    summary = {
        "bfcl_eval_version": "2026.3.23",
        "n": total["n"],
        "agreement": total["agree"] / max(total["n"], 1),
        "by_source": {
            k: {**dict(v), "agreement": v["agree"] / max(v["n"], 1)}
            for k, v in sorted(stats.items())
        },
        "disagreements": disagreements,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(f"n={summary['n']} agreement={summary['agreement']:.4%}")
    for k, v in summary["by_source"].items():
        print(f"  {k:32s} n={v['n']:5d} agree={v['agreement']:.4%} bfcl_valid={v['bfcl_valid']}")


if __name__ == "__main__":
    main()
