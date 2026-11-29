"""Final-answer scoring for GSM8K-style math.

The answer is read from the last ``\\boxed{...}``; without one, from a trailing "answer is X"
or the last number in the text. Numeric answers compare with a relative tolerance; anything
else (fractions, LaTeX) goes through math-verify. math-verify can be slow on adversarial input,
which is why the service runs scorers in a process pool with a timeout.
"""

from __future__ import annotations

import re

from clpg.schemas.core import Failure, FailureKind, ScoreResult

_NUM = r"-?\d[\d,]*(?:\.\d+)?"
_NUM_RE = re.compile(_NUM)
_ANSWER_IS_RE = re.compile(r"answer\s*(?:is|:)\s*\$?\s*(" + _NUM + ")", re.IGNORECASE)


def last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j].strip()
    return None


def extract_answer(text: str) -> str | None:
    boxed = last_boxed(text)
    if boxed is not None:
        return boxed
    m = _ANSWER_IS_RE.findall(text)
    if m:
        return str(m[-1])
    nums = _NUM_RE.findall(text)
    return nums[-1] if nums else None


def _to_float(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "").strip()
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s).strip()
    try:
        return float(s)
    except ValueError:
        return None


def answers_match(pred: str, gold: str) -> bool:
    p, g = _to_float(pred), _to_float(gold)
    if p is not None and g is not None:
        return abs(p - g) <= 1e-6 * max(1.0, abs(g))
    try:
        from math_verify import parse, verify

        return bool(verify(parse(f"${gold}$"), parse(f"${pred}$")))
    except Exception:
        return False


def score_math(completion: str, gold: str) -> ScoreResult:
    pred = extract_answer(completion)
    if pred is None:
        return ScoreResult(correct=False, score=0.0, failure=Failure(kind=FailureKind.no_answer))
    if answers_match(pred, gold):
        return ScoreResult(correct=True, score=1.0, parsed=pred)
    return ScoreResult(
        correct=False,
        score=0.0,
        parsed=pred,
        failure=Failure(kind=FailureKind.wrong_answer, expected=gold, got=pred),
    )
