"""Topics across a person's chats, and what the person said about them.

Revision ID: a4d9c6e2f718
Revises: b8d5f3e06c47
Create Date: 2026-12-24
"""
import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import ARRAY, UUID

revision = "a4d9c6e2f718"
down_revision = "b8d5f3e06c47"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("context_clusters", sa.Column("topic", sa.Boolean, nullable=False, server_default="false"))
    op.add_column("context_clusters", sa.Column("named_by_person", sa.Boolean, nullable=False, server_default="false"))
    op.add_column("context_clusters", sa.Column("named_at", sa.Integer, nullable=False, server_default="0"))
    op.add_column("context_clusters", sa.Column("called_before", ARRAY(sa.Text), nullable=False, server_default="{}"))
    op.add_column("context_clusters", sa.Column("joined_into", UUID(as_uuid=True), nullable=True))
    op.create_foreign_key("context_clusters_joined_into_fkey", "context_clusters", "context_clusters", ["joined_into"], ["id"], ondelete="SET NULL")
    op.add_column("context_clusters", sa.Column("removed_at", sa.DateTime(timezone=True), nullable=True))
    op.execute("UPDATE context_clusters SET topic = true, named_by_person = true WHERE conversation_id IS NULL")     # made by hand, for any chat
    op.create_index("ix_episodic_cluster_links_cluster_id", "episodic_cluster_links", ["cluster_id"])
    op.create_table("topic_parts",                                # one subject of one chat, in a few words: what topics are made of
                    sa.Column("id", UUID(as_uuid=True), primary_key=True),
                    sa.Column("topic_id", UUID(as_uuid=True), sa.ForeignKey("context_clusters.id", ondelete="CASCADE"), nullable=False, index=True),
                    sa.Column("conversation_id", UUID(as_uuid=True), sa.ForeignKey("conversations.id", ondelete="CASCADE"), nullable=True, index=True),
                    sa.Column("subject", sa.Text, nullable=False),
                    sa.Column("about", sa.Text, nullable=False, server_default=""),
                    sa.Column("exchanges", ARRAY(UUID(as_uuid=True)), nullable=False, server_default="{}"),
                    sa.Column("embedding", Vector(1024), nullable=True),
                    sa.Column("at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()))
    op.create_table("topic_read",                                 # exchanges ICE has sorted, whether or not they went anywhere
                    sa.Column("exchange_id", UUID(as_uuid=True), primary_key=True),
                    sa.Column("at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()))
    op.create_table("topic_says",                                 # the person put it in, or took it out
                    sa.Column("exchange_id", UUID(as_uuid=True), primary_key=True),
                    sa.Column("topic_id", UUID(as_uuid=True), sa.ForeignKey("context_clusters.id", ondelete="CASCADE"), primary_key=True),
                    sa.Column("belongs", sa.Boolean, nullable=False),
                    sa.Column("at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()))


def downgrade() -> None:
    op.drop_table("topic_says")
    op.drop_table("topic_read")
    op.drop_table("topic_parts")
    op.drop_index("ix_episodic_cluster_links_cluster_id", "episodic_cluster_links")
    op.drop_constraint("context_clusters_joined_into_fkey", "context_clusters", type_="foreignkey")
    for name in ("removed_at", "joined_into", "called_before", "named_at", "named_by_person", "topic"):
        op.drop_column("context_clusters", name)
