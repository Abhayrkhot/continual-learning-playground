"""Parse uploaded agent traces (JSONL, optionally gzipped) into normalized trace rows.

Accepted line formats (detected per line):

* ``native``: ``{"sample_id", "messages": [...], "completion"?, "finish_reason"?, "metadata"?}``;
  without ``completion`` the final assistant message (content + tool_calls) is the answer.
* ``openai_log``: a logged chat-completions exchange,
  ``{"sample_id", "request": {"messages", "tools"?}, "response": {"choices": [...]}}``.
* ``offline_record``: rows of our offline evaluator's ``samples.jsonl.gz``
  (``{"id", "completion", "finish_reason", ...}``), so cluster runs can be rescored here.

Every line is validated independently; bad lines are reported with their line number and do not
block the rest of the file.
"""

from __future__ import annotations

import gzip
import hashlib
import io
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import orjson
from pydantic import ValidationError

from clpg.inference.client import tool_calls_to_text
from clpg.schemas.core import Message

MAX_LINE_BYTES = 2 * 1024 * 1024


@dataclass
class TraceRow:
    sample_id: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    completion: str
    finish_reason: str | None
    meta: dict[str, Any]
    fmt: str

    @property
    def content_hash(self) -> str:
        blob = orjson.dumps([self.messages, self.completion], option=orjson.OPT_SORT_KEYS)
        return hashlib.sha256(blob).hexdigest()


@dataclass
class ParseReport:
    rows: list[TraceRow] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    formats: Counter[str] = field(default_factory=Counter)
    rejected: int = 0

    def reject(self, line: int, error: str) -> None:
        self.rejected += 1
        if len(self.errors) < 100:
            self.errors.append({"line": line, "error": error})


def iter_lines(data: bytes) -> Iterator[bytes]:
    if data[:2] == b"\x1f\x8b":
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as f:
            yield from f
    else:
        yield from io.BytesIO(data)


def _validate_messages(msgs: Any) -> list[dict[str, Any]]:
    if not isinstance(msgs, list):
        raise ValueError("messages must be a list")
    return [Message.model_validate(m).model_dump(exclude_none=True) for m in msgs]


def _final_assistant(msgs: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i]["role"] == "assistant":
            return tool_calls_to_text(msgs[i]), msgs[:i]
    raise ValueError("no assistant message to score")


def parse_line(obj: dict[str, Any]) -> TraceRow:
    meta = dict(obj.get("metadata") or {})
    if "request" in obj and "response" in obj:
        sid = obj.get("sample_id") or meta.get("sample_id")
        req, resp = obj["request"], obj["response"]
        msgs = _validate_messages(req.get("messages"))
        choice = (resp.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        completion = tool_calls_to_text(message)
        return TraceRow(
            sample_id=_sid(sid),
            messages=[
                *msgs,
                Message.model_validate(message | {"role": "assistant"}).model_dump(
                    exclude_none=True
                ),
            ],
            tools=req.get("tools"),
            completion=completion,
            finish_reason=choice.get("finish_reason"),
            meta=meta | {"model": resp.get("model") or req.get("model")},
            fmt="openai_log",
        )
    if "messages" in obj:
        msgs = _validate_messages(obj["messages"])
        if isinstance(obj.get("completion"), str):
            completion = obj["completion"]
        else:
            completion, _ = _final_assistant(msgs)
        return TraceRow(
            sample_id=_sid(obj.get("sample_id")),
            messages=msgs,
            tools=obj.get("tools"),
            completion=completion,
            finish_reason=obj.get("finish_reason"),
            meta=meta | ({"model": obj["model"]} if obj.get("model") else {}),
            fmt="native",
        )
    if "id" in obj and isinstance(obj.get("completion"), str):
        return TraceRow(
            sample_id=_sid(obj["id"]),
            messages=[{"role": "assistant", "content": obj["completion"]}],
            tools=None,
            completion=obj["completion"],
            finish_reason=obj.get("finish_reason"),
            meta=meta,
            fmt="offline_record",
        )
    raise ValueError(
        "unrecognized trace format (need messages, request/response, or id+completion)"
    )


def _sid(v: Any) -> str:
    if not isinstance(v, str) or not v:
        raise ValueError("sample_id is required")
    return v


def parse_upload(data: bytes, known_ids: set[str]) -> ParseReport:
    rep = ParseReport()
    seen: set[str] = set()
    for n, raw in enumerate(iter_lines(data), start=1):
        if not raw.strip():
            continue
        if len(raw) > MAX_LINE_BYTES:
            rep.reject(n, f"line exceeds {MAX_LINE_BYTES} bytes")
            continue
        try:
            obj = orjson.loads(raw)
            if not isinstance(obj, dict):
                raise ValueError("line is not a JSON object")
            row = parse_line(obj)
        except (orjson.JSONDecodeError, ValueError, ValidationError, TypeError, KeyError) as e:
            msg = e.errors()[0]["msg"] if isinstance(e, ValidationError) else str(e)
            rep.reject(n, msg[:300])
            continue
        if row.sample_id not in known_ids:
            rep.reject(n, f"unknown sample_id {row.sample_id!r}")
            continue
        if row.sample_id in seen:
            rep.reject(n, f"duplicate sample_id {row.sample_id!r}")
            continue
        seen.add(row.sample_id)
        rep.formats[row.fmt] += 1
        rep.rows.append(row)
    return rep
