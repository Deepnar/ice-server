"""What a person says about an answer or a memory: good, wrong, not true any more, not for this chat.

Revision ID: c9e1a7d5f204
Revises: b7d2f4a96c13
Create Date: 2026-12-23
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

revision = "c9e1a7d5f204"
down_revision = "b7d2f4a96c13"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "feedback",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("conversation_id", UUID(as_uuid=True), sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True),
        sa.Column("message_id", UUID(as_uuid=True), nullable=True, index=True),
        sa.Column("fact_id", UUID(as_uuid=True), sa.ForeignKey("codex_facts.id", ondelete="CASCADE"), nullable=True),
        sa.Column("verdict", sa.Text, nullable=False),
        sa.Column("note", sa.Text, nullable=False, server_default=""),
        sa.Column("noticed_by_ice", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False))


def downgrade() -> None:
    op.drop_table("feedback")
