"""Parse tool calls out of raw model completions.

The same parser feeds the GRPO reward and the evaluation scorer, so train and eval read model
outputs identically. It accepts the Hermes / Qwen format (``<tool_call>{json}</tool_call>``,
any number of blocks) and, as a fallback, a bare JSON object or list of objects with
``name`` + ``arguments`` (or ``parameters``). ``canonical`` records whether the tagged format
was used, so the reward can prefer it while accuracy measures the call itself.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from clpg.schemas.core import ToolCall

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_TOOL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:json|python)?\s*(.*?)\s*```$", re.DOTALL)


@dataclass
class Parsed:
    calls: list[ToolCall] = field(default_factory=list)
    text: str = ""
    error: str | None = None
    canonical: bool = False
    had_markers: bool = False


def _to_call(obj: Any) -> ToolCall | None:
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    if not isinstance(name, str) or not name:
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            return None
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None
    return ToolCall(name=name, arguments=args)


def _loads_lenient(s: str) -> Any:
    s = s.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    # Common slips: trailing commas, or several objects on separate lines.
    fixed = re.sub(r",\s*([}\]])", r"\1", s)
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass
    objs, dec, i = [], json.JSONDecoder(), 0
    while i < len(fixed):
        while i < len(fixed) and fixed[i] in " \t\r\n,":
            i += 1
        if i >= len(fixed):
            break
        obj, end = dec.raw_decode(fixed, i)  # raises JSONDecodeError
        objs.append(obj)
        i = end
    return objs


def parse_tool_calls(completion: str) -> Parsed:
    text = _THINK_RE.sub("", completion).strip()
    blocks = _TOOL_RE.findall(text)
    if blocks:
        out = Parsed(canonical=True, had_markers=True)
        out.text = _TOOL_RE.sub("", text).strip()
        for raw in blocks:
            try:
                obj = _loads_lenient(raw)
            except json.JSONDecodeError as e:
                out.error = f"invalid JSON in <tool_call>: {e.msg}"
                out.calls = []
                return out
            items = obj if isinstance(obj, list) else [obj]
            for item in items:
                call = _to_call(item)
                if call is None:
                    out.error = "tool call is not an object with a string 'name'"
                    out.calls = []
                    return out
                out.calls.append(call)
        return out

    body = text
    m = _FENCE_RE.match(body)
    if m:
        body = m.group(1)
    if body[:1] in "{[":
        try:
            obj = _loads_lenient(body)
        except json.JSONDecodeError as e:
            return Parsed(text=text, error=f"invalid JSON: {e.msg}", had_markers=True)
        items = obj if isinstance(obj, list) else [obj]
        calls = [_to_call(i) for i in items]
        if items and all(c is not None for c in calls):
            return Parsed(calls=[c for c in calls if c is not None], had_markers=True)
        return Parsed(text=text, error="JSON is not a tool call", had_markers=True)
    return Parsed(text=text)
