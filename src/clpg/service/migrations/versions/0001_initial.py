"""Initial schema (as first deployed: every JSON column was jsonb).

Revision ID: 0001
Revises:
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")
    op.create_table(
        "samples",
        sa.Column("id", sa.Text, primary_key=True),
        sa.Column("suite", sa.Text, nullable=False),
        sa.Column("task", sa.Text, nullable=False),
        sa.Column("category", sa.Text),
        sa.Column("payload", JSONB, nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index("ix_samples_suite", "samples", ["suite"])
    op.create_table(
        "runs",
        sa.Column(
            "id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")
        ),
        sa.Column("name", sa.Text, nullable=False),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("status", sa.Text, nullable=False),
        sa.Column("model_label", sa.Text),
        sa.Column("config", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("suites", JSONB, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("parent_id", UUID(as_uuid=True), sa.ForeignKey("runs.id", ondelete="SET NULL")),
        sa.Column("n_total", sa.Integer, nullable=False, server_default=sa.text("0")),
        sa.Column("n_done", sa.Integer, nullable=False, server_default=sa.text("0")),
        sa.Column("n_errors", sa.Integer, nullable=False, server_default=sa.text("0")),
        sa.Column("summary", JSONB),
        sa.Column("error", sa.Text),
        sa.Column("attempts", sa.Integer, nullable=False, server_default=sa.text("0")),
        sa.Column("lease_owner", sa.Text),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
    )
    op.create_index("ix_runs_claim", "runs", ["status", "created_at"])
    op.create_index("ix_runs_created", "runs", ["created_at"])
    op.create_table(
        "results",
        sa.Column(
            "run_id",
            UUID(as_uuid=True),
            sa.ForeignKey("runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("sample_id", sa.Text, nullable=False),
        sa.Column("suite", sa.Text, nullable=False),
        sa.Column("category", sa.Text),
        sa.Column("completion", sa.Text),
        sa.Column("finish_reason", sa.Text),
        sa.Column("correct", sa.Boolean),
        sa.Column("score", sa.Float),
        sa.Column("failure_kind", sa.Text),
        sa.Column("failure", JSONB),
        sa.Column("canonical", sa.Boolean),
        sa.Column("error", sa.Text),
        sa.Column("latency_ms", sa.Float),
        sa.Column("prompt_tokens", sa.Integer),
        sa.Column("completion_tokens", sa.Integer),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("run_id", "sample_id"),
    )
    op.create_index("ix_results_run_suite", "results", ["run_id", "suite"])
    op.create_index("ix_results_run_failure", "results", ["run_id", "failure_kind"])
    op.create_table(
        "traces",
        sa.Column(
            "run_id",
            UUID(as_uuid=True),
            sa.ForeignKey("runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("sample_id", sa.Text, nullable=False),
        sa.Column("messages", JSONB, nullable=False),
        sa.Column("tools", JSONB),
        sa.Column("meta", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("content_hash", sa.Text, nullable=False),
        sa.PrimaryKeyConstraint("run_id", "sample_id"),
    )
    op.create_table(
        "training_metrics",
        sa.Column(
            "run_id",
            UUID(as_uuid=True),
            sa.ForeignKey("runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("step", sa.Integer, nullable=False),
        sa.Column("metrics", JSONB, nullable=False),
        sa.PrimaryKeyConstraint("run_id", "step"),
    )
    op.create_table(
        "training_rollouts",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column(
            "run_id",
            UUID(as_uuid=True),
            sa.ForeignKey("runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("step", sa.Integer, nullable=False),
        sa.Column("sample_id", sa.Text),
        sa.Column("reward", sa.Float, nullable=False),
        sa.Column("correct", sa.Boolean),
        sa.Column("failure_kind", sa.Text),
        sa.Column("completion", sa.Text),
    )
    op.create_index("ix_rollouts_run_step", "training_rollouts", ["run_id", "step"])


def downgrade() -> None:
    for t in ["training_rollouts", "training_metrics", "traces", "results", "runs", "samples"]:
        op.drop_table(t)
