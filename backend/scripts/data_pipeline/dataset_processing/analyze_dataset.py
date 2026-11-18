"""
====================================================================================================
PURANANURU RAG - DATASET PROFILER & ANALYZER
====================================================================================================

PURPOSE:
    Profiles the Purananuru Golden Dataset JSON file (data/Golden_Dataset.json), analyzing field
    completeness, verse number sequences, metadata distributions (poets, thinai, thurai), and glossary counts.

EXECUTION ROLE:
    [Setup & Ingestion Batch Script] - Run during dataset validation and schema design.

TECHNIQUES & ALGORITHMS:
    - Counter Distribution Profiling: Measures frequencies of poets, thinai, thurai, themes, key phrases.
    - Completeness Ratio Calculation: Evaluates missingness per attribute across 400 verse objects.

HOW IT WORKS:
    1. Loads data/Golden_Dataset.json.
    2. Checks required schema keys across records.
    3. Analyzes verse number continuity and duplicate entries.
    4. Computes frequency distribution counters for poets, thinai, thurai, and themes.
    5. Prints formatted profile summary report to stdout.
====================================================================================================
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent
REPO_ROOT = PROJECT_ROOT
DATASET_PATH = REPO_ROOT / "data" / "Golden_Dataset.json"



def is_empty(value: Any) -> bool:
    """Return True when a dataset value is empty or missing."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, dict)):
        return len(value) == 0
    return False


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}\n"
            "Place Golden_Dataset.json under the repository data/ directory."
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list):
        raise ValueError("Expected Golden_Dataset.json to contain a JSON array.")

    required_fields = [
        "verse_number",
        "title",
        "poet",
        "patron",
        "thinai",
        "thurai",
        "notes",
        "text_original",
        "word_by_word",
        "explanation_tamil",
        "explanation_english",
        "themes",
        "key_phrases",
    ]

    verse_numbers: list[int] = []
    poets = Counter()
    patrons = Counter()
    thinai_values = Counter()
    thurai_values = Counter()
    themes = Counter()

    total_glossary_entries = 0
    glossary_missing_english = 0
    glossary_missing_modern_tamil = 0
    glossary_missing_grammar = 0

    print("=" * 70)
    print("PURANANURU GOLDEN DATASET ANALYSIS")
    print("=" * 70)

    print(f"\nDataset file: {DATASET_PATH}")
    print(f"Total records: {len(dataset)}")

    # ------------------------------------------------------------------
    # Record structure and field completeness
    # ------------------------------------------------------------------
    print("\nFIELD COMPLETENESS")
    print("-" * 70)

    for field in required_fields:
        present = sum(
            1
            for record in dataset
            if isinstance(record, dict) and field in record and not is_empty(record[field])
        )
        missing = len(dataset) - present
        percentage = (present / len(dataset) * 100) if dataset else 0
        print(f"{field:25} {present:5}/{len(dataset)} ({percentage:6.2f}%)  missing={missing}")

    # ------------------------------------------------------------------
    # Verse numbers
    # ------------------------------------------------------------------
    print("\nVERSE NUMBERS")
    print("-" * 70)

    for record in dataset:
        number = record.get("verse_number")
        if isinstance(number, int):
            verse_numbers.append(number)

    duplicate_numbers = [
        number for number, count in Counter(verse_numbers).items() if count > 1
    ]

    if verse_numbers:
        min_number = min(verse_numbers)
        max_number = max(verse_numbers)
        expected = set(range(min_number, max_number + 1))
        actual = set(verse_numbers)
        missing_numbers = sorted(expected - actual)

        print(f"Minimum verse number : {min_number}")
        print(f"Maximum verse number : {max_number}")
        print(f"Valid integer numbers: {len(verse_numbers)}")
        print(f"Duplicate numbers    : {duplicate_numbers or 'None'}")
        print(
            f"Missing numbers      : "
            f"{missing_numbers[:50] if missing_numbers else 'None'}"
        )
        if len(missing_numbers) > 50:
            print(f"                       ... and {len(missing_numbers) - 50} more")

    # ------------------------------------------------------------------
    # Metadata distributions
    # ------------------------------------------------------------------
    for record in dataset:
        if not isinstance(record, dict):
            continue

        for field, counter in [
            ("poet", poets),
            ("patron", patrons),
            ("thinai", thinai_values),
            ("thurai", thurai_values),
        ]:
            value = record.get(field)
            if isinstance(value, str) and value.strip():
                counter[value.strip()] += 1

        for theme in record.get("themes", []) or []:
            if isinstance(theme, str) and theme.strip():
                themes[theme.strip()] += 1

    def print_counter(title: str, counter: Counter[str], limit: int = 30) -> None:
        print(f"\n{title}")
        print("-" * 70)
        print(f"Unique values: {len(counter)}")
        for value, count in counter.most_common(limit):
            print(f"{count:5}  {value}")
        if len(counter) > limit:
            print(f"... {len(counter) - limit} more")

    print_counter("POETS", poets)
    print_counter("PATRONS", patrons)
    print_counter("THINAI", thinai_values)
    print_counter("THURAI", thurai_values)
    print_counter("THEMES", themes)

    # ------------------------------------------------------------------
    # Glossary analysis
    # ------------------------------------------------------------------
    print("\nWORD-BY-WORD / GLOSSARY ANALYSIS")
    print("-" * 70)

    for record in dataset:
        glossary = record.get("word_by_word", {})
        if not isinstance(glossary, dict):
            continue

        total_glossary_entries += len(glossary)

        for entry in glossary.values():
            if not isinstance(entry, dict):
                continue

            if is_empty(entry.get("english")):
                glossary_missing_english += 1
            if is_empty(entry.get("modern_tamil")):
                glossary_missing_modern_tamil += 1
            if is_empty(entry.get("grammar")):
                glossary_missing_grammar += 1

    print(f"Total glossary entries        : {total_glossary_entries}")
    print(f"Missing English               : {glossary_missing_english}")
    print(f"Missing Modern Tamil          : {glossary_missing_modern_tamil}")
    print(f"Missing Grammar               : {glossary_missing_grammar}")

    # ------------------------------------------------------------------
    # Themes and key phrases
    # ------------------------------------------------------------------
    total_key_phrases = 0

    for record in dataset:
        key_phrases = record.get("key_phrases", [])
        if isinstance(key_phrases, list):
            total_key_phrases += len(key_phrases)

    print("\nOTHER COLLECTIONS")
    print("-" * 70)
    print(f"Total key phrase entries       : {total_key_phrases}")
    print(f"Unique themes                  : {len(themes)}")

    # ------------------------------------------------------------------
    # Data quality checks
    # ------------------------------------------------------------------
    invalid_records = [
        index + 1
        for index, record in enumerate(dataset)
        if not isinstance(record, dict)
    ]

    print("\nDATA QUALITY")
    print("-" * 70)
    print(f"Non-object records             : {invalid_records or 'None'}")

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print("\nUse this report to finalize the PostgreSQL schema before")
    print("creating SQLAlchemy models and Alembic migrations.")


if __name__ == "__main__":
    main()
