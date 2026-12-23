"""A chat that no other chat may use, while it still uses the others itself.

Revision ID: b7d2f4a96c13
Revises: a3c7e5f10b92
Create Date: 2026-12-23
"""
import sqlalchemy as sa
from alembic import op

revision = "b7d2f4a96c13"
down_revision = "a3c7e5f10b92"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("conversations", sa.Column("used_elsewhere", sa.Boolean, nullable=False, server_default=sa.true()))


def downgrade() -> None:
    op.drop_column("conversations", "used_elsewhere")
