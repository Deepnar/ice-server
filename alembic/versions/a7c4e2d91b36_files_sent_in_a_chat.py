"""Pictures and sound sent in a chat, and how far a recording or a scanned document has been read.

Revision ID: a7c4e2d91b36
Revises: c9e1a7d5f204
Create Date: 2026-12-24
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = "a7c4e2d91b36"
down_revision = "c9e1a7d5f204"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "attachments",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("conversation_id", UUID(as_uuid=True), sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True),
        sa.Column("message_id", UUID(as_uuid=True), nullable=False, index=True),
        sa.Column("position", sa.Integer, nullable=False, server_default="0"),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("name", sa.Text, nullable=False),
        sa.Column("mime", sa.Text, nullable=False),
        sa.Column("data", sa.LargeBinary, nullable=False),
        sa.Column("width", sa.Integer, nullable=True),
        sa.Column("height", sa.Integer, nullable=True),
        sa.Column("says", sa.Text, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False))
    op.add_column("documents", sa.Column("read_so_far", JSONB, nullable=True))


def downgrade() -> None:
    op.drop_column("documents", "read_so_far")
    op.drop_table("attachments")
