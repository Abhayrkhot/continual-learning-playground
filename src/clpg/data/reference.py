"""Convert a single ground-truth answer into the BFCL "possible answer" reference format."""

from __future__ import annotations

from typing import Any

from clpg.schemas.core import JSON, ToolSpec

OMIT = ""  # BFCL convention: "" among acceptable values means the parameter may be left out


def bfclify(value: Any) -> Any:
    """Plain value -> BFCL candidate: dicts map each key to a list of acceptable values."""
    if isinstance(value, dict):
        return {k: [bfclify(v)] for k, v in value.items()}
    if isinstance(value, list):
        return [bfclify(v) for v in value]
    return value


def calls_to_reference(calls: list[JSON], tools: list[ToolSpec]) -> JSON:
    """`calls` is ``[{"name": str, "arguments": {...}}]``.

    For a parameter the answer sets to its declared default, omitting it is equivalent. For an
    optional parameter the answer leaves out, the model may omit it or pass the default; any
    other value changes the call's behavior and is wrong.
    """
    by_name = {t.name: t for t in tools}
    out: list[JSON] = []
    for call in calls:
        name = call["name"]
        args: JSON = call.get("arguments") or {}
        spec = by_name.get(name)
        props: JSON = spec.parameters.get("properties", {}) if spec else {}
        required = set(spec.parameters.get("required", [])) if spec else set()
        acceptable: dict[str, list[Any]] = {}
        for arg, value in args.items():
            vals: list[Any] = [bfclify(value)]
            p = props.get(arg, {})
            if arg not in required and "default" in p and p["default"] == value:
                vals.append(OMIT)
            acceptable[arg] = vals
        for prop, p in props.items():
            if prop in args or prop in required:
                continue
            vals = [OMIT]
            if "default" in p and p["default"] not in (None, OMIT):
                vals.append(bfclify(p["default"]))
            acceptable[prop] = vals
        out.append({name: acceptable})
    return {"calls": out, "order_sensitive": False}
