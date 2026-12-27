"""Tasks ICE noticed by itself: the exchange each was left in, and when it was said to be finished.

Revision ID: a9d4f1c86e27
Revises: e3a7c9b24d86
Create Date: 2026-12-27
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

revision = "a9d4f1c86e27"
down_revision = "e3a7c9b24d86"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("tasks", sa.Column("source_batch", UUID(as_uuid=True), nullable=True))
    op.add_column("tasks", sa.Column("said_done_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column("tasks", "said_done_at")
    op.drop_column("tasks", "source_batch")
