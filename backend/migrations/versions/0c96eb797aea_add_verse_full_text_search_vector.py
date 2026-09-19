"""add verse full text search vector

Revision ID: <KEEP_GENERATED_REVISION_ID>
Revises: a5db1881bb0d
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "0c96eb797aea"
down_revision: Union[str, Sequence[str], None] = "a5db1881bb0d"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


SEARCH_VECTOR_EXPRESSION = """
setweight(to_tsvector('simple', coalesce(title, '')), 'A') ||
setweight(to_tsvector('simple', coalesce(text_original, '')), 'A') ||
setweight(to_tsvector('simple', coalesce(explanation_tamil, '')), 'B') ||
setweight(to_tsvector('simple', coalesce(explanation_english, '')), 'B') ||
setweight(to_tsvector('simple', coalesce(poet, '')), 'A') ||
setweight(to_tsvector('simple', coalesce(patron, '')), 'A') ||
setweight(to_tsvector('simple', coalesce(thinai, '')), 'A') ||
setweight(to_tsvector('simple', coalesce(thurai, '')), 'A') ||
setweight(to_tsvector('simple', coalesce(notes, '')), 'C') ||
setweight(to_tsvector('simple', coalesce(themes::text, '')), 'C') ||
setweight(to_tsvector('simple', coalesce(key_phrases::text, '')), 'C')
"""


def upgrade() -> None:
    op.add_column(
        "verses",
        sa.Column(
            "search_vector",
            postgresql.TSVECTOR(),
            sa.Computed(
                SEARCH_VECTOR_EXPRESSION,
                persisted=True,
            ),
            nullable=False,
        ),
    )

    op.create_index(
        "ix_verses_search_vector",
        "verses",
        ["search_vector"],
        unique=False,
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index(
        "ix_verses_search_vector",
        table_name="verses",
    )

    op.drop_column(
        "verses",
        "search_vector",
    )