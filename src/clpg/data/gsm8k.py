"""GSM8K grade-school math (continual round 2 and the forgetting check)."""

from __future__ import annotations

import hashlib
from typing import Any

from clpg.schemas.core import Message, Sample, Task


def final_answer(solution: str) -> str:
    return solution.split("####")[-1].strip().replace(",", "")


def to_samples(rows: list[dict[str, Any]], split: str) -> list[Sample]:
    out = []
    for i, r in enumerate(rows):
        out.append(
            Sample(
                id=f"gsm8k-{split}-{i}",
                suite=f"gsm8k_{split}",
                task=Task.math,
                messages=[Message(role="user", content=r["question"])],
                reference={"answer": final_answer(r["answer"])},
                meta={"category": "gsm8k"},
            )
        )
    return out


def split_train(samples: list[Sample], n_val: int = 500) -> tuple[list[Sample], list[Sample]]:
    """Deterministic validation carve-out from the official train split."""
    ranked = sorted(samples, key=lambda s: hashlib.sha1(s.id.encode()).hexdigest())
    val = [s.model_copy(update={"suite": "gsm8k_val"}) for s in ranked[:n_val]]
    train = [s.model_copy(update={"suite": "gsm8k_train"}) for s in ranked[n_val:]]
    return train, val
