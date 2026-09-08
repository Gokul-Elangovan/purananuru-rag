from datetime import datetime

from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    Index,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base


class VerseGlossaryEntry(Base):
    __tablename__ = "verse_glossary_entries"

    __table_args__ = (
        Index(
            "ix_verse_glossary_entries_phrase",
            "phrase",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)

    verse_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("verses.id", ondelete="CASCADE"),
        nullable=False,
    )

    phrase: Mapped[str] = mapped_column(Text, nullable=False)
    english: Mapped[str] = mapped_column(Text, nullable=False)
    modern_tamil: Mapped[str | None] = mapped_column(Text)
    grammar: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    verse: Mapped["Verse"] = relationship(
        back_populates="glossary_entries",
    )
