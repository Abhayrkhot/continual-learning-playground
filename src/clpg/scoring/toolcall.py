"""AST checker for tool calls, following BFCL's rules, with structured failure reasons.

Rules (from BFCL's ``ast_checker``):

* function names must match exactly;
* every required parameter must be present, and no parameter outside the schema / answer;
* types are checked exactly (``bool`` is not an ``int``), except that an ``int`` is accepted
  where a ``float`` (JSON ``number``) is expected; array items are type-checked too;
* strings are compared after BFCL's standardization (drop spaces and ``,./-_*^``, lowercase,
  ``'`` -> ``"``), also inside lists and dicts;
* a parameter the model omits is fine only if ``""`` is among its acceptable values;
* parallel calls are matched without regard to order and the counts must agree.

Where BFCL stops at the first error, this checker also returns *what* went wrong (the
``Failure``), which is what the triage view and the playground group by.

``variables=True`` reproduces BFCL's remaining type rules, used only on BFCL suites so our
numbers are comparable with the official scorer:

* when an answer's acceptable values have a different type than the schema (BFCL's way of
  writing a variable such as ``"data['sales']"`` for an array), a value of the answer's type is
  accepted and compared exactly;
* list items are type-checked one level deep and strictly: an ``int`` is accepted for a
  ``float`` argument but not inside a ``float`` array (``[1, 3]`` fails where ``[1.0, 3.0]`` is
  expected), unless an acceptable value before the first matching list is not a list at all
  (BFCL then passes the check). Found by the parity run on real model outputs.

APIGen data is scored with strict schema types instead, and answers that contradict their
schema are dropped at build time.
"""

from __future__ import annotations

import re
from typing import Any

from clpg.schemas.core import JSON, Failure, FailureKind, ScoreResult, ToolCall, ToolSpec

_STD_RE = re.compile(r"[ \,\.\/\-\_\*\^]")
OMIT = ""

# Severity order used to report the most informative failure when no call matches.
_RANK = {
    FailureKind.wrong_arg_value: 0,
    FailureKind.wrong_arg_type: 1,
    FailureKind.unexpected_arg: 2,
    FailureKind.missing_required_arg: 3,
    FailureKind.wrong_function: 4,
    FailureKind.hallucinated_function: 5,
}


def standardize(s: str) -> str:
    return _STD_RE.sub("", s).lower().replace("'", '"')


def _type_ok(value: Any, typ: str | None, items: JSON | None = None) -> bool:
    if typ is None or typ == "any":
        return True
    if typ == "string":
        return type(value) is str
    if typ == "integer":
        return type(value) is int
    if typ in ("number", "float"):
        return type(value) in (int, float)
    if typ == "boolean":
        return type(value) is bool
    if typ in ("array", "tuple"):
        if type(value) is not list:
            return False
        if items and "type" in items:
            return all(_type_ok(v, items["type"], items.get("items")) for v in value)
        return True
    if typ in ("object", "dict"):
        return type(value) is dict
    return True


_PY_TYPES: dict[str, type] = {
    "string": str,
    "any": str,
    "integer": int,
    "number": float,
    "float": float,
    "boolean": bool,
    "array": list,
    "tuple": list,
    "object": dict,
    "dict": dict,
}


def _bfcl_nested_ok(value: list[Any], items: JSON | None, acceptable: list[Any]) -> bool:
    """BFCL's nested type check for a list argument (``type_checker`` with a nested type): one
    level deep, against each acceptable value in order; a non-list acceptable value passes."""
    nested = _PY_TYPES.get(str(items.get("type"))) if items else None
    if nested is None:
        return True
    for cand in acceptable:
        if not isinstance(cand, list):
            return True
        cand_type = _answer_type(cand)
        if all(
            type(v) is nested or (cand_type is not None and type(v) is cand_type) for v in value
        ):
            return True
    return False


def _answer_type(acceptable: list[Any]) -> type | None:
    for a in acceptable:
        if not (isinstance(a, str) and a == OMIT):
            return type(a)
    return None


def _eq(a: Any, b: Any) -> bool:
    """Equality that does not let True == 1 or 1.0 == True slip through."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    return bool(a == b)


def _value_in(value: Any, acceptable: list[Any]) -> bool:
    """`acceptable` is a list of candidates. A candidate is a scalar, a list (elementwise), or a
    BFCL dict mapping key -> list of acceptable candidates for that key."""
    return any(_match(value, c) for c in acceptable)


def _match(value: Any, cand: Any) -> bool:
    if isinstance(value, dict):
        if not isinstance(cand, dict):
            return False
        for k, v in value.items():
            if k not in cand or not _value_in(v, _as_list(cand[k])):
                return False
        return all(k in value or OMIT in _as_list(acc) for k, acc in cand.items())
    if isinstance(value, list):
        if not isinstance(cand, list) or len(cand) != len(value):
            return False
        return all(_match(v, c) for v, c in zip(value, cand, strict=True))
    if isinstance(value, str):
        return isinstance(cand, str) and standardize(value) == standardize(cand)
    if isinstance(cand, (dict, list, str)):
        return False
    return _eq(value, cand)


def _as_list(acc: Any) -> list[Any]:
    return acc if isinstance(acc, list) else [acc]


def _resolve_type(
    spec: ToolSpec, param: str, overrides: dict[str, str]
) -> tuple[str | None, JSON | None]:
    prop = spec.parameters.get("properties", {}).get(param, {})
    typ = overrides.get(f"{spec.name}.{param}", prop.get("type"))
    items = prop.get("items")
    if items is not None:
        item_override = overrides.get(f"{spec.name}.{param}[]")
        if item_override:
            items = {**items, "type": item_override}
    return typ, items


def check_call(
    call: ToolCall,
    exp_name: str,
    exp_args: dict[str, list[Any]],
    tools: dict[str, ToolSpec],
    overrides: dict[str, str],
    variables: bool = False,
) -> Failure | None:
    if call.name != exp_name:
        kind = (
            FailureKind.wrong_function if call.name in tools else FailureKind.hallucinated_function
        )
        return Failure(kind=kind, function=call.name, expected=exp_name, got=call.name)
    spec = tools.get(exp_name)
    if spec is None:  # answer names a function not offered; nothing to type-check against
        spec = ToolSpec(name=exp_name)
    props = spec.parameters.get("properties", {})
    for req in spec.parameters.get("required", []):
        if req not in call.arguments:
            return Failure(
                kind=FailureKind.missing_required_arg,
                function=exp_name,
                argument=req,
                detail="required by the schema",
            )
    for arg, value in call.arguments.items():
        if arg not in props or arg not in exp_args:
            return Failure(
                kind=FailureKind.unexpected_arg,
                function=exp_name,
                argument=arg,
                got=value,
                detail="not in schema" if arg not in props else "not set in the answer",
            )
        typ, items = _resolve_type(spec, arg, overrides)
        if typ in ("number", "float") and type(value) is int:
            value = float(value)
        is_variable = False
        if variables:
            if typ == "any":
                typ = "string"  # BFCL maps "any" to str and relies on the variable rule
            ans_type = _answer_type(exp_args[arg])
            is_variable = ans_type is not None and ans_type is not _PY_TYPES.get(str(typ))
            if typ in ("array", "tuple") and type(value) is list:
                type_ok = _bfcl_nested_ok(value, items, exp_args[arg])
            else:
                type_ok = _type_ok(value, typ, items) or (
                    ans_type is not None and type(value) is ans_type
                )
        else:
            type_ok = _type_ok(value, typ, items)
        if not type_ok:
            return Failure(
                kind=FailureKind.wrong_arg_type,
                function=exp_name,
                argument=arg,
                expected=typ,
                got=type(value).__name__,
            )
        acceptable = [a for a in exp_args[arg] if not (isinstance(a, str) and a == OMIT)]
        if is_variable:
            ok = any(value == a for a in acceptable)  # BFCL: plain membership, no normalization
        else:
            ok = _value_in(value, acceptable)
            if not ok and variables and value == [] and OMIT in exp_args[arg]:
                ok = True  # BFCL's list checker turns "" into [] while standardizing
        if not ok:
            return Failure(
                kind=FailureKind.wrong_arg_value,
                function=exp_name,
                argument=arg,
                expected=acceptable,
                got=value,
            )
    for arg, acceptable in exp_args.items():
        if arg not in call.arguments and OMIT not in acceptable:
            return Failure(
                kind=FailureKind.missing_required_arg,
                function=exp_name,
                argument=arg,
                expected=acceptable,
                detail="required by the answer",
            )
    return None


def score_calls(
    calls: list[ToolCall],
    reference: JSON,
    tools: list[ToolSpec] | None,
    overrides: dict[str, str] | None = None,
    variables: bool = False,
) -> ScoreResult:
    expected: list[JSON] = reference.get("calls", [])
    tool_map = {t.name: t for t in tools or []}
    overrides = overrides or {}
    parsed = [c.model_dump() for c in calls]

    if not expected:
        if calls:
            return ScoreResult(
                correct=False,
                score=0.0,
                parsed=parsed,
                failure=Failure(kind=FailureKind.unexpected_call, function=calls[0].name),
            )
        return ScoreResult(correct=True, score=1.0, parsed=parsed)
    if not calls:
        return ScoreResult(
            correct=False,
            score=0.0,
            parsed=parsed,
            failure=Failure(kind=FailureKind.no_call, expected=len(expected)),
        )

    unmatched = list(range(len(calls)))
    matched = 0
    first_failure: Failure | None = None
    for ei, exp in enumerate(expected):
        exp_name, exp_args = next(iter(exp.items()))
        best: Failure | None = None
        hit = None
        for ci in unmatched:
            f = check_call(calls[ci], exp_name, exp_args, tool_map, overrides, variables)
            if f is None:
                hit = ci
                break
            f.call_index = ci
            if best is None or _RANK.get(f.kind, 9) < _RANK.get(best.kind, 9):
                best = f
        if hit is not None:
            unmatched.remove(hit)
            matched += 1
        elif first_failure is None:
            first_failure = best or Failure(kind=FailureKind.wrong_count, call_index=ei)

    denom = max(len(expected), len(calls))
    partial = matched / denom
    if matched == len(expected) and len(calls) == len(expected):
        return ScoreResult(correct=True, score=1.0, parsed=parsed)
    if len(calls) != len(expected) and (first_failure is None or matched == len(expected)):
        first_failure = Failure(
            kind=FailureKind.wrong_count, expected=len(expected), got=len(calls)
        )
    return ScoreResult(correct=False, score=partial, parsed=parsed, failure=first_failure)
