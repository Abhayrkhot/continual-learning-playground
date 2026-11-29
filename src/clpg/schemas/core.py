"""Core data contracts shared by the dataset builders, scorers, trainer and service.

A `Sample` is one evaluation (or training) item. Its `reference` is task specific:

* tool calling: ``{"calls": [{fn_name: {param: [acceptable values]}}], "order_sensitive": false}``,
  the BFCL "possible answer" format. An empty ``calls`` list means the right answer is to make
  no call (irrelevance). The empty string ``""`` among acceptable values means the parameter may
  be omitted.
* math: ``{"answer": "18"}``.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

JSON = dict[str, Any]


class Task(StrEnum):
    toolcall = "toolcall"
    math = "math"


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[JSON] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class ToolSpec(BaseModel):
    """A function in OpenAI / JSON Schema form (what chat templates expect)."""

    name: str
    description: str = ""
    parameters: JSON = Field(default_factory=lambda: {"type": "object", "properties": {}})

    def openai(self) -> JSON:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolCall(BaseModel):
    name: str
    arguments: JSON = Field(default_factory=dict)


class Sample(BaseModel):
    id: str
    suite: str
    task: Task
    messages: list[Message]
    tools: list[ToolSpec] | None = None
    reference: JSON
    meta: JSON = Field(default_factory=dict)


class FailureKind(StrEnum):
    """Root causes the scorers can attribute a failure to.

    Ordered roughly from "the output is unusable" to "close but wrong".
    """

    truncated = "truncated"
    parse_error = "parse_error"
    no_call = "no_call"
    unexpected_call = "unexpected_call"
    wrong_count = "wrong_count"
    hallucinated_function = "hallucinated_function"
    wrong_function = "wrong_function"
    missing_required_arg = "missing_required_arg"
    unexpected_arg = "unexpected_arg"
    wrong_arg_type = "wrong_arg_type"
    wrong_arg_value = "wrong_arg_value"
    no_answer = "no_answer"
    wrong_answer = "wrong_answer"
    scorer_error = "scorer_error"


class Failure(BaseModel):
    kind: FailureKind
    detail: str = ""
    call_index: int | None = None
    function: str | None = None
    argument: str | None = None
    expected: Any = None
    got: Any = None


class ScoreResult(BaseModel):
    correct: bool
    score: float = Field(ge=0.0, le=1.0, description="1.0 if correct; partial credit when defined")
    failure: Failure | None = None
    parsed: Any = None
