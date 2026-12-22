"""Every exchange cut into pieces of two or three sentences, each with its own vector.

Revision ID: a3c7e5f10b92
Revises: f2b6d9e31a08
Create Date: 2026-12-22
"""
import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import HALFVEC
from sqlalchemy.dialects.postgresql import UUID

revision = "a3c7e5f10b92"
down_revision = "f2b6d9e31a08"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "episodic_pieces",
        sa.Column("turn_id", UUID(as_uuid=True), sa.ForeignKey("episodic_memory.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("piece", sa.Integer, primary_key=True),
        sa.Column("start", sa.Integer, nullable=False),
        sa.Column("stop", sa.Integer, nullable=False),
        sa.Column("embedding", HALFVEC(1024), nullable=False))


def downgrade() -> None:
    op.drop_table("episodic_pieces")
