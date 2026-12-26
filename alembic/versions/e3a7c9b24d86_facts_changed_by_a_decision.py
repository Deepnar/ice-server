"""The decision that has since changed what a fact says.

Revision ID: e3a7c9b24d86
Revises: d2f6b8a13c75
Create Date: 2026-12-26
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

revision = "e3a7c9b24d86"
down_revision = "d2f6b8a13c75"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("codex_facts", sa.Column("changed_by", UUID(as_uuid=True), sa.ForeignKey("decisions.id", ondelete="SET NULL", name="codex_facts_changed_by_fkey"), nullable=True))
    op.create_index("ix_codex_facts_changed_by", "codex_facts", ["changed_by"])


def downgrade() -> None:
    op.drop_index("ix_codex_facts_changed_by", table_name="codex_facts")
    op.drop_column("codex_facts", "changed_by")
