"""add pg_trgm fuzzy indexes

Revision ID: b6e1a90c23f1
Revises: 0c96eb797aea
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "b6e1a90c23f1"
down_revision: Union[str, Sequence[str], None] = "0c96eb797aea"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Enable pg_trgm extension if not already present
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm;")

    # 2. GIN trigram index on verses.poet
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_verses_poet_trgm ON verses USING gin (poet gin_trgm_ops);"
    )

    # 3. GIN trigram index on verses.patron
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_verses_patron_trgm ON verses USING gin (patron gin_trgm_ops);"
    )

    # 4. GIN trigram index on verses.title
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_verses_title_trgm ON verses USING gin (title gin_trgm_ops);"
    )

    # 5. GIN trigram index on verse_glossary_entries.phrase
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_verse_glossary_phrase_trgm ON verse_glossary_entries USING gin (phrase gin_trgm_ops);"
    )

    # 6. GIN trigram index on verse_glossary_entries.modern_tamil
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_verse_glossary_modern_tamil_trgm ON verse_glossary_entries USING gin (modern_tamil gin_trgm_ops);"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_verse_glossary_modern_tamil_trgm;")
    op.execute("DROP INDEX IF EXISTS ix_verse_glossary_phrase_trgm;")
    op.execute("DROP INDEX IF EXISTS ix_verses_title_trgm;")
    op.execute("DROP INDEX IF EXISTS ix_verses_patron_trgm;")
    op.execute("DROP INDEX IF EXISTS ix_verses_poet_trgm;")
    op.execute("DROP EXTENSION IF EXISTS pg_trgm;")
