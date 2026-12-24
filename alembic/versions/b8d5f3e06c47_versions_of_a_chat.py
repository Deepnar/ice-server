"""Versions of a chat (a message edited or answered again), and chats begun from another.

Revision ID: b8d5f3e06c47
Revises: a7c4e2d91b36
Create Date: 2026-12-24
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

revision = "b8d5f3e06c47"
down_revision = "a7c4e2d91b36"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for name in ("branch_of", "version_of"):
        op.add_column("conversations", sa.Column(name, UUID(as_uuid=True), nullable=True))
        op.create_foreign_key(f"conversations_{name}_fkey", "conversations", "conversations", [name], ["id"], ondelete="SET NULL")
        op.create_index(f"ix_conversations_{name}", "conversations", [name])
    op.add_column("conversations", sa.Column("branch_until", sa.DateTime(timezone=True), nullable=True))
    op.add_column("chat_keys", sa.Column("after", sa.Text, nullable=True))
    op.add_column("chat_keys", sa.Column("message_id", UUID(as_uuid=True), nullable=True))
    for table in ("episodic_memory", "cold_storage"):         # a chat's exchanges in their order
        op.create_index(f"ix_{table}_said_in", table, ["conversation_id", "timestamp"])


def downgrade() -> None:
    for table in ("episodic_memory", "cold_storage"):
        op.drop_index(f"ix_{table}_said_in", table)
    op.drop_column("chat_keys", "message_id")
    op.drop_column("chat_keys", "after")
    for name in ("version_of", "branch_of"):
        op.drop_index(f"ix_conversations_{name}", "conversations")
        op.drop_constraint(f"conversations_{name}_fkey", "conversations", type_="foreignkey")
        op.drop_column("conversations", name)
    op.drop_column("conversations", "branch_until")
