"""Chats any app can list and be recognised in: titles, chat keys, and the memories each answer was given.

Revision ID: e1a4c7d20f55
Revises: d5e8a1c3b7f2
Create Date: 2026-12-22
"""
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

from alembic import op

revision = "e1a4c7d20f55"
down_revision = "d5e8a1c3b7f2"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("conversations", sa.Column("title", sa.Text(), nullable=True))
    op.add_column("episodic_memory", sa.Column("memories_used", JSONB(), nullable=True))
    op.create_table(
        "chat_keys",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("key", sa.Text(), nullable=False),
        sa.Column("conversation_id", UUID(as_uuid=True), sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True)))
    op.create_index("ix_chat_keys_key", "chat_keys", ["key"])
    op.create_index("ix_chat_keys_conversation_id", "chat_keys", ["conversation_id"])


def downgrade() -> None:
    op.drop_table("chat_keys")
    op.drop_column("episodic_memory", "memories_used")
    op.drop_column("conversations", "title")
