"""A project's own documents, cut into passages.

Revision ID: d2f6b8a13c75
Revises: a4d9c6e2f718
Create Date: 2026-12-26
"""
import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import HALFVEC
from sqlalchemy.dialects.postgresql import TSVECTOR, UUID

revision = "d2f6b8a13c75"
down_revision = "a4d9c6e2f718"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "project_passages",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("project_id", UUID(as_uuid=True), sa.ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True),
        sa.Column("path", sa.Text, nullable=False),
        sa.Column("place", sa.Integer, nullable=False),
        sa.Column("line", sa.Integer, nullable=False),
        sa.Column("heading", sa.Text, nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("file_hash", sa.Text, nullable=False),
        sa.Column("text_hash", sa.Text, nullable=False),
        sa.Column("changed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("embedding", HALFVEC(1024), nullable=False),
        sa.Column("search_words", TSVECTOR, sa.Computed("ice_words(path || ' ' || heading || ' ' || text)", persisted=True)))


def downgrade() -> None:
    op.drop_table("project_passages")
