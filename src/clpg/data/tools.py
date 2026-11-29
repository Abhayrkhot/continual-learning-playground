"""Normalize tool definitions from different sources into JSON Schema (OpenAI function format).

Chat templates render tools as JSON Schema, so every source is converted here. Two source
types are not expressible in JSON Schema and matter to the checker: BFCL's ``tuple`` (an array
that is compared as a tuple) and ``any``. They are rendered as ``array`` / ``string`` in the
prompt, the same mapping BFCL uses for OpenAI-style models, and recorded as checker overrides.
"""

from __future__ import annotations

import ast
import re
from typing import Any

from clpg.schemas.core import JSON, ToolSpec

# BFCL "gorilla" types -> JSON Schema types (mirrors BFCL's GORILLA_TO_OPENAPI for Python).
_BFCL_TYPES = {
    "integer": "integer",
    "int": "integer",
    "number": "number",
    "float": "number",
    "double": "number",
    "string": "string",
    "str": "string",
    "boolean": "boolean",
    "bool": "boolean",
    "array": "array",
    "list": "array",
    "tuple": "array",
    "dict": "object",
    "object": "object",
    "any": "string",
}

# Overrides map "fn.param" -> source type the checker should apply instead of the schema type.
Overrides = dict[str, str]


def _bfcl_schema(node: JSON, path: str, overrides: Overrides) -> JSON:
    out: JSON = {}
    src_type = str(node.get("type", "any")).lower()
    out["type"] = _BFCL_TYPES.get(src_type, "string")
    if src_type in ("tuple", "any", "float"):
        overrides[path] = src_type
    for key in ("description", "enum", "default", "format", "maximum", "minimum"):
        if key in node:
            out[key] = node[key]
    if "items" in node and isinstance(node["items"], dict):
        out["items"] = _bfcl_schema(node["items"], path + "[]", overrides)
    if "properties" in node and isinstance(node["properties"], dict):
        out["properties"] = {
            k: _bfcl_schema(v, f"{path}.{k}", overrides) for k, v in node["properties"].items()
        }
        if "required" in node:
            out["required"] = list(node["required"])
    return out


def bfcl_function_to_spec(fn: JSON) -> tuple[ToolSpec, Overrides]:
    overrides: Overrides = {}
    params = fn.get("parameters") or {"type": "dict", "properties": {}}
    schema = _bfcl_schema(params, fn["name"], overrides)
    schema["type"] = "object"
    schema.setdefault("properties", {})
    schema.setdefault("required", [])
    overrides.pop(fn["name"], None)
    desc = fn.get("description", "")
    return ToolSpec(name=fn["name"], description=desc, parameters=schema), overrides


# ----------------------------------------------------------------------------------------------
# xLAM (APIGen) tools: {"name", "description", "parameters": {param: {"type": "str, optional",
# "description", "default"}}} with Python-ish type strings.

_XLAM_DEFAULT_RE = re.compile(r"default\s*[=:]?\s*(.+)$", re.IGNORECASE)


def _split_top(s: str) -> list[str]:
    """Split on commas that are not inside brackets."""
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in s:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


def _py_type_to_schema(t: str) -> JSON:
    t = t.strip()
    low = t.lower()
    m = re.match(r"^(list|set|tuple|sequence|iterable)\s*\[(.*)\]$", low)
    if m:
        inner = _split_top(t[t.index("[") + 1 : -1])
        schema: JSON = {"type": "array"}
        if m.group(1) != "tuple" and len(inner) == 1 and inner[0] != "...":
            schema["items"] = _py_type_to_schema(inner[0])
        elif inner and len({i.lower() for i in inner if i != "..."}) == 1:
            schema["items"] = _py_type_to_schema(inner[0])
        return schema
    if low.startswith("union[") or low.startswith("optional["):
        inner = [i.lower() for i in _split_top(t[t.index("[") + 1 : -1])]
        inner = [i for i in inner if i not in ("none", "nonetype")]
        if inner and set(inner) <= {"int", "float"}:
            return {"type": "number"} if "float" in inner else {"type": "integer"}
        if len(inner) == 1:
            return _py_type_to_schema(inner[0])
        return {"type": "string"}
    if low.startswith(("dict", "mapping")):
        return {"type": "object"}
    base = {
        "str": "string",
        "string": "string",
        "int": "integer",
        "integer": "integer",
        "float": "number",
        "number": "number",
        "bool": "boolean",
        "boolean": "boolean",
        "list": "array",
        "set": "array",
        "tuple": "array",
        "array": "array",
        "dict": "object",
        "object": "object",
    }.get(low)
    return {"type": base or "string"}


def _parse_default(raw: str) -> Any:
    raw = raw.strip()
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw.strip("'\"")


def xlam_tool_to_spec(tool: JSON) -> ToolSpec:
    props: JSON = {}
    required: list[str] = []
    for pname, p in (tool.get("parameters") or {}).items():
        type_str = str(p.get("type", "str"))
        parts = _split_top(type_str)
        base = parts[0] if parts else "str"
        flags = [x.lower() for x in parts[1:]]
        schema = _py_type_to_schema(base)
        if p.get("description"):
            schema["description"] = p["description"]
        optional = any(f.startswith("optional") for f in flags)
        default: Any = p.get("default", None)
        for f in parts[1:]:
            m = _XLAM_DEFAULT_RE.search(f)
            if m and default in (None, ""):
                default = _parse_default(m.group(1))
        if default not in (None, ""):
            schema["default"] = default
            optional = True
        props[pname] = schema
        if not optional:
            required.append(pname)
    return ToolSpec(
        name=tool["name"],
        description=tool.get("description", "") or "",
        parameters={"type": "object", "properties": props, "required": required},
    )


def openai_tool_to_spec(tool: JSON) -> ToolSpec:
    fn = tool.get("function", tool)
    params = fn.get("parameters") or {"type": "object", "properties": {}}
    params = dict(params)
    params["type"] = "object"
    params.setdefault("properties", {})
    params.setdefault("required", [])
    return ToolSpec(name=fn["name"], description=fn.get("description", "") or "", parameters=params)


def any_tool_to_spec(tool: JSON) -> ToolSpec:
    """Dispatch on shape: OpenAI function objects vs xLAM's flat parameter dicts."""
    if "function" in tool or tool.get("type") == "function":
        return openai_tool_to_spec(tool)
    params = tool.get("parameters")
    if isinstance(params, dict) and ("properties" in params or params.get("type") == "object"):
        return openai_tool_to_spec(tool)
    return xlam_tool_to_spec(tool)
