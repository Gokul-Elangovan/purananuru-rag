from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base


class VerseEmbedding(Base):
    __tablename__ = "verse_embeddings"

    __table_args__ = (
        UniqueConstraint(
            "verse_id",
            "embedding_type",
            "model_name",
            name="uq_verse_embeddings_identity",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)

    verse_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("verses.id", ondelete="CASCADE"),
        nullable=False,
    )

    embedding_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    embedding: Mapped[list[float]] = mapped_column(
        Vector(768),
        nullable=False,
    )

    model_name: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    verse: Mapped["Verse"] = relationship(
        back_populates="embeddings",
    )
