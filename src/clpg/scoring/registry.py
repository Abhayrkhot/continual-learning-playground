"""One entry point that scores a completion for any sample. Used by the trainer's reward
function, the offline evaluator and the service's scoring pool."""

from __future__ import annotations

from clpg.schemas.core import Failure, FailureKind, Sample, ScoreResult, Task
from clpg.scoring.math import score_math
from clpg.scoring.parse import parse_tool_calls
from clpg.scoring.toolcall import score_calls


def score_sample(sample: Sample, completion: str, finish_reason: str | None = None) -> ScoreResult:
    truncated = finish_reason == "length"
    try:
        if sample.task is Task.toolcall:
            parsed = parse_tool_calls(completion)
            if parsed.error is not None:
                kind = FailureKind.truncated if truncated else FailureKind.parse_error
                return ScoreResult(
                    correct=False, score=0.0, failure=Failure(kind=kind, detail=parsed.error)
                )
            result = score_calls(
                parsed.calls,
                sample.reference,
                sample.tools,
                sample.meta.get("type_overrides"),
                variables=sample.meta.get("checker") == "bfcl",
            )
        else:
            result = score_math(completion, str(sample.reference["answer"]))
    except Exception as e:  # a scorer bug must not take down a run; it is recorded instead
        return ScoreResult(
            correct=False,
            score=0.0,
            failure=Failure(kind=FailureKind.scorer_error, detail=f"{type(e).__name__}: {e}"),
        )
    if truncated and not result.correct:
        prior = result.failure.kind.value if result.failure else ""
        result.failure = Failure(kind=FailureKind.truncated, detail=f"would be: {prior}")
    return result


def is_canonical_format(sample: Sample, completion: str) -> bool:
    """Whether the output uses the model's native format (tagged tool calls / boxed answer)."""
    if sample.task is Task.toolcall:
        parsed = parse_tool_calls(completion)
        expects_calls = bool(sample.reference.get("calls"))
        return parsed.error is None and (parsed.canonical if expects_calls else not parsed.calls)
    return "\\boxed" in completion


__all__ = ["Task", "is_canonical_format", "score_sample"]
