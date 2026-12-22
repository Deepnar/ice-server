"""The starting point: ICE's whole database, in one step (alembic/baseline.sql).

It replaces the 52 steps of the research period, which only ever ran on the database they grew with and failed on an empty one. Taken from
that database's own structure, because the ORM does not name its search indexes. A database already at this step is left as it is; the
old steps are in the history of this repository and of ice-research.

Revision ID: d5e8a1c3b7f2
Revises:
Create Date: 2026-12-22
"""
from pathlib import Path

from alembic import op

revision = "d5e8a1c3b7f2"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.get_bind().exec_driver_sql((Path(__file__).parents[1] / "baseline.sql").read_text(encoding="utf-8"))


def downgrade() -> None:
    raise NotImplementedError("this is the first step; to start over, use an empty database")
