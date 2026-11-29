"""Candidate base models. Chat-template kwargs are applied identically in training and eval."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hf_id: str
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    max_model_len: int = 16384


MODELS: dict[str, ModelSpec] = {
    m.name: m
    for m in [
        ModelSpec("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B-Instruct"),
        ModelSpec("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct"),
        ModelSpec("qwen3-0.6b", "Qwen/Qwen3-0.6B", {"enable_thinking": False}),
        ModelSpec("qwen3-1.7b", "Qwen/Qwen3-1.7B", {"enable_thinking": False}),
    ]
}


def get_model(name: str) -> ModelSpec:
    try:
        return MODELS[name]
    except KeyError:
        raise KeyError(f"unknown model {name!r}; known: {sorted(MODELS)}") from None
