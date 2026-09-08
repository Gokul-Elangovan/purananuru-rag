import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


import json

from sqlalchemy import select

from app.database import SessionLocal
from app.models import Book, Verse, VerseGlossaryEntry

PROJECT_ROOT = Path(__file__).resolve().parents[2]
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


def ingest(data: list[dict]) -> tuple[int, int]:
    session = SessionLocal()

    try:
        book = get_or_create_book(session)

        verse_count = 0
        glossary_count = 0

        for record in data:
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
                    title=record["title"],
                    poet=record.get("poet"),
                    patron=record.get("patron"),
                    thinai=record.get("thinai"),
                    thurai=record.get("thurai"),
                    notes=record.get("notes"),
                    text_original=record["text_original"],
                    explanation_tamil=record["explanation_tamil"],
                    explanation_english=record["explanation_english"],
                    themes=record["themes"],
                    key_phrases=record["key_phrases"],
                )

                session.add(verse)
                session.flush()

                verse_count += 1

            word_by_word = record.get("word_by_word") or {}

            existing_phrases = {
                phrase
                for phrase in session.scalars(
                    select(VerseGlossaryEntry.phrase).where(
                        VerseGlossaryEntry.verse_id == verse.id
                    )
                )
            }

            for phrase, glossary in word_by_word.items():
                if phrase in existing_phrases:
                    continue

                entry = VerseGlossaryEntry(
                    verse_id=verse.id,
                    phrase=phrase,
                    english=glossary.get("english", ""),
                    modern_tamil=glossary.get("modern_tamil"),
                    grammar=glossary.get("grammar"),
                )

                session.add(entry)
                glossary_count += 1

        session.commit()

        return verse_count, glossary_count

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

    verses_inserted, glossary_inserted = ingest(data)

    print()
    print("Ingestion completed successfully.")
    print(f"New verses inserted: {verses_inserted}")
    print(f"New glossary entries inserted: {glossary_inserted}")


if __name__ == "__main__":
    main()