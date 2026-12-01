"""
Catalog and dictionary lookup services for Purananuru verses, glossary entries, and thinai metadata.
Shared across app.py and backend/app/api/router.py to avoid duplicated database logic.
"""

from __future__ import annotations

import re
from typing import Any
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.models import Verse, VerseEmbedding, VerseGlossaryEntry
from app.rag.thanglish_transliteration import ThanglishTransliterationService
from app.utils.text_normalizer import normalize_text

# Core classical Sangam Puram thinais matched against dataset strings
CANONICAL_THINAIS = [
    ("பாடாண்", "Paadaan (Praise & Patronage)"),
    ("வாகை", "Vagai (Victory & Virtue)"),
    ("பொதுவியல்", "Pothuviyal (General & Philosophical)"),
    ("காஞ்சி", "Kanchi (Impermanence & Resolve)"),
    ("தும்பை", "Tumbai (Pitched Battle)"),
    ("வஞ்சி", "Vanji (Invasion & Conquest)"),
    ("கரந்தை", "Karanthai (Cattle Recovery)"),
    ("வெட்சி", "Vetchi (Cattle Raiding)"),
    ("நொச்சி", "Nochi (Fortress Defense)"),
    ("உழிஞை", "Uzhinjai (Siege)"),
    ("கைக்கிளை", "Kaikkilai (Unrequited Love)"),
    ("பெருந்திணை", "Perunthinai (Mismatched Love)"),
]


def lookup_dictionary(
    db: Session,
    query: str,
    limit: int = 20,
    transliterator: ThanglishTransliterationService | None = None,
) -> list[dict[str, Any]]:
    """Search 9,597 word-by-word glossary entries by Tamil phrase, modern Tamil, or English meaning."""
    cleaned = normalize_text(query)
    if not cleaned:
        return []

    terms = [cleaned]
    if re.search(r"[a-zA-Z]", cleaned) and transliterator is not None:
        tr = transliterator.transliterate(cleaned)
        if tr and tr != cleaned and re.search(r"[\u0B80-\u0BFF]", tr):
            terms.append(tr)

    like_clauses = []
    for t in terms:
        like_clauses.extend([
            VerseGlossaryEntry.phrase.ilike(f"%{t}%"),
            VerseGlossaryEntry.english.ilike(f"%{t}%"),
            VerseGlossaryEntry.modern_tamil.ilike(f"%{t}%"),
        ])

    stmt = (
        select(
            VerseGlossaryEntry.id,
            VerseGlossaryEntry.phrase,
            VerseGlossaryEntry.english,
            VerseGlossaryEntry.modern_tamil,
            VerseGlossaryEntry.grammar,
            Verse.verse_number,
            Verse.title,
            Verse.poet,
        )
        .join(Verse, VerseGlossaryEntry.verse_id == Verse.id)
        .where(or_(*like_clauses))
        .order_by(Verse.verse_number.asc(), VerseGlossaryEntry.id.asc())
        .limit(limit)
    )
    rows = db.execute(stmt).all()

    # Fallback to pg_trgm similarity on phrase/modern_tamil if exact substring didn't match
    if not rows:
        tamil_term = terms[-1]
        if re.search(r"[\u0B80-\u0BFF]", tamil_term):
            sim_expr = func.greatest(
                func.coalesce(func.word_similarity(tamil_term, VerseGlossaryEntry.phrase), 0.0),
                func.coalesce(func.word_similarity(tamil_term, VerseGlossaryEntry.modern_tamil), 0.0),
            ).label("sim")
            fuzzy_stmt = (
                select(
                    VerseGlossaryEntry.id,
                    VerseGlossaryEntry.phrase,
                    VerseGlossaryEntry.english,
                    VerseGlossaryEntry.modern_tamil,
                    VerseGlossaryEntry.grammar,
                    Verse.verse_number,
                    Verse.title,
                    Verse.poet,
                )
                .join(Verse, VerseGlossaryEntry.verse_id == Verse.id)
                .where(sim_expr > 0.35)
                .order_by(sim_expr.desc())
                .limit(limit)
            )
            rows = db.execute(fuzzy_stmt).all()

    return [
        {
            "id": r.id,
            "phrase": r.phrase,
            "english": r.english,
            "modern_tamil": r.modern_tamil or "",
            "grammar": r.grammar or "",
            "verse_number": r.verse_number,
            "verse_title": r.title,
            "poet": r.poet or "",
        }
        for r in rows
    ]


def get_verse_by_number(db: Session, verse_number: int) -> dict[str, Any] | None:
    """Fetch full verse metadata, explanations, and word-by-word glossary entries."""
    verse = db.scalar(select(Verse).where(Verse.verse_number == verse_number))
    if verse is None:
        return None

    glossary_rows = db.scalars(
        select(VerseGlossaryEntry)
        .where(VerseGlossaryEntry.verse_id == verse.id)
        .order_by(VerseGlossaryEntry.id.asc())
    ).all()

    return {
        "verse_id": verse.id,
        "verse_number": verse.verse_number,
        "title": verse.title,
        "poet": verse.poet,
        "patron": verse.patron,
        "thinai": verse.thinai,
        "thurai": verse.thurai,
        "notes": verse.notes,
        "text_original": verse.text_original,
        "explanation_tamil": verse.explanation_tamil,
        "explanation_english": verse.explanation_english,
        "themes": verse.themes or [],
        "key_phrases": verse.key_phrases or [],
        "glossary": [
            {
                "phrase": g.phrase,
                "english": g.english,
                "modern_tamil": g.modern_tamil or "",
                "grammar": g.grammar or "",
            }
            for g in glossary_rows
        ],
    }


def list_thinais(db: Session) -> list[dict[str, Any]]:
    """Return canonical thinai categories with live corpus verse counts."""
    raw_thinais = db.scalars(select(Verse.thinai)).all()
    results = []
    for tamil_name, label in CANONICAL_THINAIS:
        stem = tamil_name[:3]
        if tamil_name == "வஞ்சி":
            count = sum(1 for t in raw_thinais if t and ("வஞ்சி" in t or "வல்சி" in t))
        elif tamil_name == "நொச்சி":
            count = sum(1 for t in raw_thinais if t and ("நொச்சி" in t or "நொட்சி" in t))
        else:
            count = sum(1 for t in raw_thinais if t and (tamil_name in t or stem in t))
        if count > 0:
            results.append({"key": tamil_name, "label": label, "count": count})
    return results


def get_database_health(db: Session) -> dict[str, Any]:
    """Check DB connectivity and return non-sensitive corpus readiness counts."""
    verse_count = db.scalar(select(func.count(Verse.id))) or 0
    embedding_count = db.scalar(select(func.count(VerseEmbedding.id))) or 0
    glossary_count = db.scalar(select(func.count(VerseGlossaryEntry.id))) or 0
    return {
        "database": "connected",
        "verses": int(verse_count),
        "embeddings": int(embedding_count),
        "glossary_entries": int(glossary_count),
    }

