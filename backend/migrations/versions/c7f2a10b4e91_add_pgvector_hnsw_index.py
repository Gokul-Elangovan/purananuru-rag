"""add pgvector hnsw cosine index

Revision ID: c7f2a10b4e91
Revises: b6e1a90c23f1
"""

from typing import Sequence, Union
from alembic import op


revision: str = "c7f2a10b4e91"
down_revision: Union[str, Sequence[str], None] = "b6e1a90c23f1"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_verse_embeddings_hnsw_cosine "
        "ON verse_embeddings USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 64);"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_verse_embeddings_hnsw_cosine;")

