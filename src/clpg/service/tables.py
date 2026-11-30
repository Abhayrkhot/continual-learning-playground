"""Postgres schema (SQLAlchemy Core). Postgres is both the store and the job queue.

* ``samples``: every dataset sample, keyed by sample id, with the full `Sample` as ``json``.
  Not ``jsonb``: jsonb sorts object keys, which reorders tool schemas and therefore changes the
  rendered prompt (found by the service-vs-offline parity check; migration 0002).
* ``runs``: one evaluation, import or training run. Queued eval runs are claimed by workers with
  ``FOR UPDATE SKIP LOCKED`` and held under a lease that the worker keeps extending; a run whose
  lease lapsed (worker died) is claimable again.
* ``results``: one row per (run, sample). The primary key makes writes idempotent, so a resumed
  run only does the samples that have no row yet.
* ``traces``: full agent transcripts (uploaded or produced by eval runs) for the trace viewer.
* ``training_metrics`` / ``training_rollouts``: per-step trainer telemetry and sampled rollouts.
"""

from __future__ import annotations

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    PrimaryKeyConstraint,
    Table,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSON, JSONB, UUID

metadata = MetaData()

samples = Table(
    "samples",
    metadata,
    Column("id", Text, primary_key=True),
    Column("suite", Text, nullable=False),
    Column("task", Text, nullable=False),
    Column("category", Text),
    Column("payload", JSON, nullable=False),  # key order matters: it is the prompt
    Column("created_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
    Index("ix_samples_suite", "suite"),
)

runs = Table(
    "runs",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")),
    Column("name", Text, nullable=False),
    Column("kind", Text, nullable=False),  # eval | import | training
    Column("status", Text, nullable=False),  # queued|running|cancelling|cancelled|succeeded|failed
    Column("model_label", Text),
    Column("config", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    Column("suites", JSONB, nullable=False, server_default=text("'[]'::jsonb")),
    Column("parent_id", UUID(as_uuid=True), ForeignKey("runs.id", ondelete="SET NULL")),
    Column("n_total", Integer, nullable=False, server_default=text("0")),
    Column("n_done", Integer, nullable=False, server_default=text("0")),
    Column("n_errors", Integer, nullable=False, server_default=text("0")),
    Column("summary", JSONB),
    Column("error", Text),
    Column("attempts", Integer, nullable=False, server_default=text("0")),
    Column("lease_owner", Text),
    Column("lease_expires_at", DateTime(timezone=True)),
    Column("created_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
    Column("started_at", DateTime(timezone=True)),
    Column("finished_at", DateTime(timezone=True)),
    Index("ix_runs_claim", "status", "created_at"),
    Index("ix_runs_created", "created_at"),
)

results = Table(
    "results",
    metadata,
    Column("run_id", UUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE"), nullable=False),
    Column("sample_id", Text, nullable=False),
    Column("suite", Text, nullable=False),
    Column("category", Text),
    Column("completion", Text),
    Column("finish_reason", Text),
    Column("correct", Boolean),
    Column("score", Float),
    Column("failure_kind", Text),
    Column("failure", JSONB),
    Column("canonical", Boolean),
    Column("error", Text),  # backend error after retries; such rows are excluded from accuracy
    Column("latency_ms", Float),
    Column("prompt_tokens", Integer),
    Column("completion_tokens", Integer),
    Column("created_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
    PrimaryKeyConstraint("run_id", "sample_id"),
    Index("ix_results_run_suite", "run_id", "suite"),
    Index("ix_results_run_failure", "run_id", "failure_kind"),
)

traces = Table(
    "traces",
    metadata,
    Column("run_id", UUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE"), nullable=False),
    Column("sample_id", Text, nullable=False),
    Column("messages", JSON, nullable=False),
    Column("tools", JSON),
    Column("meta", JSONB, nullable=False, server_default=text("'{}'::jsonb")),
    Column("content_hash", Text, nullable=False),
    PrimaryKeyConstraint("run_id", "sample_id"),
)

training_metrics = Table(
    "training_metrics",
    metadata,
    Column("run_id", UUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE"), nullable=False),
    Column("step", Integer, nullable=False),
    Column("metrics", JSONB, nullable=False),
    PrimaryKeyConstraint("run_id", "step"),
)

training_rollouts = Table(
    "training_rollouts",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("run_id", UUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE"), nullable=False),
    Column("step", Integer, nullable=False),
    Column("sample_id", Text),
    Column("reward", Float, nullable=False),
    Column("correct", Boolean),
    Column("failure_kind", Text),
    Column("completion", Text),
    Index("ix_rollouts_run_step", "run_id", "step"),
)
