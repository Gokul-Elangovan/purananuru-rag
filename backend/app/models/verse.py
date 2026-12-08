from datetime import datetime

from sqlalchemy import (
    BigInteger,
    DateTime,
    FetchedValue,
    ForeignKey,
    Integer,
    Text,
    UniqueConstraint,
    func,
)
from typing import Any
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base


class Verse(Base):
    __tablename__ = "verses"

    __table_args__ = (
        UniqueConstraint(
            "book_id",
            "verse_number",
            name="uq_verses_book_verse_number",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)

    book_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("books.id"),
        nullable=False,
    )

    verse_number: Mapped[int] = mapped_column(Integer, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)

    poet: Mapped[str | None] = mapped_column(Text)
    patron: Mapped[str | None] = mapped_column(Text)
    thinai: Mapped[str | None] = mapped_column(Text)
    thurai: Mapped[str | None] = mapped_column(Text)
    notes: Mapped[str | None] = mapped_column(Text)

    text_original: Mapped[str] = mapped_column(Text, nullable=False)
    explanation_tamil: Mapped[str] = mapped_column(Text, nullable=False)
    explanation_english: Mapped[str] = mapped_column(Text, nullable=False)

    themes: Mapped[list] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
    )

    key_phrases: Mapped[list] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
    )

    search_vector: Mapped[Any] = mapped_column(
        TSVECTOR,
        FetchedValue(),
        deferred=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    book: Mapped["Book"] = relationship(back_populates="verses")

    glossary_entries: Mapped[list["VerseGlossaryEntry"]] = relationship(
        back_populates="verse",
        cascade="all, delete-orphan",
    )

    embeddings: Mapped[list["VerseEmbedding"]] = relationship(
        back_populates="verse",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<Verse(id={self.id}, verse_number={self.verse_number}, title='{self.title}')>"
