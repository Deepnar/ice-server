"""The words of each exchange and fact kept with it, so a search by words reads them instead of splitting every text again.

Revision ID: f2b6d9e31a08
Revises: e1a4c7d20f55
Create Date: 2026-12-22
"""
from alembic import op

revision = "f2b6d9e31a08"
down_revision = "e1a4c7d20f55"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # PostgreSQL refuses a word list over 1 MB. That may not stop an exchange from being saved, so for such a text
    # the list covers its first 200,000 characters.
    op.execute("""
        CREATE FUNCTION ice_words(body text) RETURNS tsvector LANGUAGE plpgsql IMMUTABLE PARALLEL SAFE AS $$
        BEGIN
            RETURN to_tsvector('pg_catalog.english', body);
        EXCEPTION WHEN program_limit_exceeded THEN
            RETURN to_tsvector('pg_catalog.english', left(body, 200000));
        END $$""")
    op.execute("""ALTER TABLE episodic_memory ADD COLUMN search_words tsvector
        GENERATED ALWAYS AS (ice_words(coalesce(raw_text, '') || ' ' || coalesce(summary_text, ''))) STORED""")
    op.execute("ALTER TABLE codex_facts ADD COLUMN search_words tsvector GENERATED ALWAYS AS (ice_words(text)) STORED")
    op.execute("CREATE INDEX ix_episodic_memory_search_words ON episodic_memory USING gin (search_words)")
    op.execute("CREATE INDEX ix_codex_facts_search_words ON codex_facts USING gin (search_words)")


def downgrade() -> None:
    op.execute("ALTER TABLE codex_facts DROP COLUMN search_words")
    op.execute("ALTER TABLE episodic_memory DROP COLUMN search_words")
    op.execute("DROP FUNCTION ice_words(text)")
