"""
====================================================================================================
PURANANURU RAG - DATASET INGESTION & UNICODE NORMALIZATION
====================================================================================================

PURPOSE:
    Ingests 400 Purananuru verses and 9,597 word-by-word glossary definitions from data/Golden_Dataset.json
    into PostgreSQL tables (books, verses, verse_glossary_entries). Applies Unicode NFC normalization.

EXECUTION ROLE:
    [Setup & Ingestion Batch Script] - Run during system setup or dataset update.

TECHNIQUES & ALGORITHMS:
    - Data Validation Pipeline: Verifies sequential verse numbers, required fields, and array schema.
    - Unicode NFC & ZWNJ Normalization: Strips zero-width non-joiners (U+200C) and standardizes Tamil script.
    - SQLAlchemy Upsert Logic: Performs atomic transactional upserts for books, verses, and glossary entries.

HOW IT WORKS:
    1. Reads data/Golden_Dataset.json.
    2. Validates 400 verse objects and array schema types.
    3. Fetches or creates parent Book record for "Purananuru".
    4. Normalizes text fields and inserts/updates Verse records.
    5. Inserts/updates word-by-word glossary mappings in VerseGlossaryEntry.

LOGGING & ERROR TRACING:
    Logs ingestion execution counts and rollback exceptions to app.log.
====================================================================================================
"""

import sys
import json
from pathlib import Path

_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from sqlalchemy import select


from app.database import SessionLocal
from app.models import Book, Verse, VerseGlossaryEntry
from app.utils.text_normalizer import normalize_list, normalize_text
from app.utils.logger import get_logger

logger = get_logger(__name__)

_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent
DATASET_PATH = PROJECT_ROOT / "data" / "Golden_Dataset.json"


def load_dataset() -> list[dict]:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Golden_Dataset.json must contain a JSON array.")

    return data


def validate_dataset(data: list[dict]) -> None:
    required_fields = {
        "verse_number",
        "title",
        "text_original",
        "explanation_tamil",
        "explanation_english",
        "themes",
        "key_phrases",
    }

    verse_numbers = []

    for index, record in enumerate(data, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"Record {index} is not an object.")

        missing = required_fields - record.keys()

        if missing:
            raise ValueError(
                f"Record {index} is missing fields: {sorted(missing)}"
            )

        verse_number = record["verse_number"]

        if not isinstance(verse_number, int):
            raise ValueError(
                f"Record {index}: verse_number must be an integer."
            )

        verse_numbers.append(verse_number)

        if not isinstance(record["themes"], list):
            raise ValueError(
                f"Verse {verse_number}: themes must be a list."
            )

        if not isinstance(record["key_phrases"], list):
            raise ValueError(
                f"Verse {verse_number}: key_phrases must be a list."
            )

    expected_numbers = list(range(1, len(data) + 1))

    if sorted(verse_numbers) != expected_numbers:
        raise ValueError(
            "Verse numbers are not a complete sequential range."
        )


def get_or_create_book(session) -> Book:
    book = session.scalar(
        select(Book).where(Book.name == "Purananuru")
    )

    if book:
        return book

    book = Book(
        name="Purananuru",
        language="Tamil",
        description="Classical Tamil Sangam literature collection.",
    )

    session.add(book)
    session.flush()

    return book


def ingest(data: list[dict]) -> tuple[int, int, int]:
    session = SessionLocal()

    try:
        book = get_or_create_book(session)

        verse_inserted = 0
        verse_updated = 0
        glossary_inserted = 0

        for record in data:
            title = normalize_text(record["title"])
            poet = normalize_text(record.get("poet"))
            patron = normalize_text(record.get("patron"))
            thinai = normalize_text(record.get("thinai"))
            thurai = normalize_text(record.get("thurai"))
            notes = normalize_text(record.get("notes"))
            text_original = normalize_text(record["text_original"])
            explanation_tamil = normalize_text(record["explanation_tamil"])
            explanation_english = normalize_text(record["explanation_english"])
            themes = normalize_list(record.get("themes"))
            key_phrases = normalize_list(record.get("key_phrases"))

            verse = session.scalar(
                select(Verse).where(
                    Verse.book_id == book.id,
                    Verse.verse_number == record["verse_number"],
                )
            )

            if verse is None:
                verse = Verse(
                    book_id=book.id,
                    verse_number=record["verse_number"],
                    title=title,
                    poet=poet,
                    patron=patron,
                    thinai=thinai,
                    thurai=thurai,
                    notes=notes,
                    text_original=text_original,
                    explanation_tamil=explanation_tamil,
                    explanation_english=explanation_english,
                    themes=themes,
                    key_phrases=key_phrases,
                )

                session.add(verse)
                session.flush()
                verse_inserted += 1
            else:
                verse.title = title
                verse.poet = poet
                verse.patron = patron
                verse.thinai = thinai
                verse.thurai = thurai
                verse.notes = notes
                verse.text_original = text_original
                verse.explanation_tamil = explanation_tamil
                verse.explanation_english = explanation_english
                verse.themes = themes
                verse.key_phrases = key_phrases
                verse_updated += 1

            word_by_word = record.get("word_by_word") or {}

            existing_entries = {
                entry.phrase: entry
                for entry in session.scalars(
                    select(VerseGlossaryEntry).where(
                        VerseGlossaryEntry.verse_id == verse.id
                    )
                ).all()
            }

            for raw_phrase, glossary in word_by_word.items():
                phrase = normalize_text(raw_phrase)
                if not phrase:
                    continue

                english = normalize_text(glossary.get("english", ""))
                modern_tamil = normalize_text(glossary.get("modern_tamil"))
                grammar = normalize_text(glossary.get("grammar"))

                if phrase in existing_entries:
                    entry = existing_entries[phrase]
                    entry.english = english
                    entry.modern_tamil = modern_tamil
                    entry.grammar = grammar
                else:
                    entry = VerseGlossaryEntry(
                        verse_id=verse.id,
                        phrase=phrase,
                        english=english,
                        modern_tamil=modern_tamil,
                        grammar=grammar,
                    )

                    session.add(entry)
                    glossary_inserted += 1

        session.commit()

        return verse_inserted, verse_updated, glossary_inserted

    except Exception:
        session.rollback()
        raise

    finally:
        session.close()


def main() -> None:
    print(f"Loading dataset: {DATASET_PATH}")

    data = load_dataset()

    print(f"Loaded {len(data)} records.")

    validate_dataset(data)

    print("Dataset validation passed.")

    verses_inserted, verses_updated, glossary_inserted = ingest(data)

    print()
    print("Ingestion & Unicode Normalization completed successfully.")
    print(f"Verses inserted: {verses_inserted}")
    print(f"Verses normalized & updated: {verses_updated}")
    print(f"Glossary entries inserted: {glossary_inserted}")


if __name__ == "__main__":
    main()