"""Store samples and traces as json, not jsonb.

jsonb sorts object keys. Sample payloads hold tool schemas, which the chat template serializes
into the prompt, so a jsonb round trip changed the prompt for every tool-calling sample (the
service-vs-offline parity check found 77.7% of held-out prompts affected). json keeps the text
as written. Existing rows keep the order jsonb gave them: re-upload samples after upgrading.

Revision ID: 0002
Revises: 0001
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

COLUMNS = [("samples", "payload"), ("traces", "messages"), ("traces", "tools")]


def upgrade() -> None:
    for table, col in COLUMNS:
        op.execute(f"ALTER TABLE {table} ALTER COLUMN {col} TYPE json USING {col}::json")


def downgrade() -> None:
    for table, col in COLUMNS:
        op.execute(f"ALTER TABLE {table} ALTER COLUMN {col} TYPE jsonb USING {col}::jsonb")
