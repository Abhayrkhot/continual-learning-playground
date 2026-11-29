"""The single prompt-rendering path for training and evaluation.

Training (TRL) receives the rendered string as a plain-text prompt and the evaluator sends the
same string to ``/v1/completions``. Neither side re-templates, so the model sees byte-identical
prompts in both (tested in tests/test_prompts.py).
"""

from __future__ import annotations

from typing import Any, Protocol

from clpg.schemas.core import JSON, Sample, Task

MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


class ChatTokenizer(Protocol):
    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any: ...


def chat_messages(sample: Sample) -> list[JSON]:
    msgs = [m.model_dump(exclude_none=True) for m in sample.messages]
    if sample.task is Task.math and msgs and msgs[-1]["role"] == "user":
        msgs[-1]["content"] = (msgs[-1].get("content") or "") + MATH_SUFFIX
    return msgs


def tool_schemas(sample: Sample) -> list[JSON] | None:
    return [t.openai() for t in sample.tools] if sample.tools else None


def render(
    sample: Sample, tokenizer: ChatTokenizer, chat_template_kwargs: JSON | None = None
) -> str:
    out = tokenizer.apply_chat_template(
        chat_messages(sample),
        tools=tool_schemas(sample),
        add_generation_prompt=True,
        tokenize=False,
        **(chat_template_kwargs or {}),
    )
    if not isinstance(out, str):
        raise TypeError("chat template did not return a string")
    return out
