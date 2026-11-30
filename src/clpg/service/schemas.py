"""API request/response models (the OpenAPI schema the web client's types are generated from)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

RunStatus = Literal["queued", "running", "cancelling", "cancelled", "succeeded", "failed"]
TERMINAL = {"cancelled", "succeeded", "failed"}


class BackendConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["completions", "chat", "mock", "replay"] = "completions"
    base_url: str | None = None
    model: str | None = None
    tokenizer: str | None = Field(default=None, description="HF id for local chat templating")
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)
    api_key_env: str | None = Field(
        default=None, description="Name of a server-side env var holding the API key (never stored)"
    )
    temperature: float = 0.0
    seed: int = 0
    # mock only
    accuracy: float | None = None
    latency_ms: float | None = None
    jitter: float | None = None
    error_rate: float | None = None
    salt: str | None = None

    @field_validator("base_url")
    @classmethod
    def _strip(cls, v: str | None) -> str | None:
        return v.rstrip("/") if v else v


class Decoding(BaseModel):
    max_tokens_tool: int = Field(default=768, ge=1, le=8192)
    max_tokens_math: int = Field(default=1024, ge=1, le=8192)


class RunCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    model_label: str | None = None
    suites: list[str] = Field(min_length=1)
    backend: BackendConfig
    decoding: Decoding = Field(default_factory=Decoding)
    concurrency: int = Field(default=128, ge=1, le=1024)
    sample_limit: int | None = Field(default=None, ge=1)
    max_error_rate: float = Field(default=0.05, ge=0, le=1)
    parent_id: uuid.UUID | None = None


class RunOut(BaseModel):
    id: uuid.UUID
    name: str
    kind: str
    status: RunStatus
    model_label: str | None
    suites: list[str]
    n_total: int
    n_done: int
    n_errors: int
    parent_id: uuid.UUID | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    error: str | None
    attempts: int
    accuracy: float | None = None
    primary_accuracy: float | None = None


class RunDetail(RunOut):
    config: dict[str, Any]
    summary: dict[str, Any] | None


class SuiteInfo(BaseModel):
    suite: str
    task: str
    n: int


class SampleUpload(BaseModel):
    inserted: int
    updated: int
    by_suite: dict[str, int]
    rejected: list[dict[str, Any]]


class ResultRow(BaseModel):
    sample_id: str
    suite: str
    category: str | None
    correct: bool | None
    score: float | None
    failure_kind: str | None
    finish_reason: str | None
    latency_ms: float | None
    completion_tokens: int | None
    error: str | None


class ResultPage(BaseModel):
    items: list[ResultRow]
    next_after: str | None


class ResultDetail(ResultRow):
    completion: str | None
    failure: dict[str, Any] | None
    canonical: bool | None
    sample: dict[str, Any]
    trace: dict[str, Any] | None


class FailureGroup(BaseModel):
    suite: str
    failure_kind: str
    n: int
    share_of_failures: float
    examples: list[str]
    top_targets: list[dict[str, Any]]


class FailureReport(BaseModel):
    run_id: uuid.UUID
    n_scored: int
    n_failed: int
    groups: list[FailureGroup]


class SuiteDelta(BaseModel):
    suite: str
    n: int
    acc_a: float
    acc_b: float
    delta: float
    ci95: list[float]
    mcnemar_p: float
    fixed: int
    broken: int
    both_correct: int
    both_wrong: int


class CompareSummary(BaseModel):
    a: uuid.UUID
    b: uuid.UUID
    overall: SuiteDelta
    suites: list[SuiteDelta]
    failure_transitions: list[dict[str, Any]]


class CompareRow(BaseModel):
    sample_id: str
    suite: str
    category: str | None
    a_correct: bool | None
    b_correct: bool | None
    a_failure: str | None
    b_failure: str | None


class TraceUploadReport(BaseModel):
    run_id: uuid.UUID | None
    accepted: int
    rejected: int
    formats: dict[str, int]
    errors: list[dict[str, Any]]


class TrainingImportReport(BaseModel):
    run_id: uuid.UUID
    steps: int
    rollouts: int


class MetricPoint(BaseModel):
    step: int
    metrics: dict[str, float]


class RewardHistogram(BaseModel):
    step_start: int
    step_end: int
    edges: list[float]
    counts: list[int]
    mean: float
    n: int


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    database: bool
    queued_runs: int
    running_runs: int
