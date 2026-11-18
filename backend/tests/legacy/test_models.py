"""
====================================================================================================
PURANANURU RAG - UNIT TEST: SQLALCHEMY MODELS
====================================================================================================

PURPOSE:
    Tests ORM model instantiation and attribute mapping for Book, Verse, VerseEmbedding, and VerseGlossaryEntry.

EXECUTION ROLE:
    [Automated Test Module] - Unit test suite for app.models.
====================================================================================================
"""

import sys
import unittest
from pathlib import Path

_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.models import Book, Verse, VerseEmbedding, VerseGlossaryEntry



class TestSQLAlchemyModels(unittest.TestCase):
    def test_book_model(self):
        book = Book(
            name="Purananuru",
            language="Tamil",
            description="Sangam poem collection",
        )
        self.assertEqual(book.name, "Purananuru")
        self.assertEqual(book.language, "Tamil")
        self.assertIn("Purananuru", repr(book))

    def test_verse_model(self):
        verse = Verse(
            verse_number=192,
            title="யாதும் ஊரே",
            text_original="யாதும் ஊரே யாவரும் கேளிர்",
            explanation_english="Every city is my native land.",
        )
        self.assertEqual(verse.verse_number, 192)
        self.assertEqual(verse.title, "யாதும் ஊரே")
        self.assertIn("192", repr(verse))

    def test_verse_embedding_model(self):
        embedding = VerseEmbedding(
            embedding_type="verse",
            model_name="sentence-transformers/LaBSE",
            embedding=[0.1] * 768,
        )
        self.assertEqual(embedding.embedding_type, "verse")
        self.assertEqual(len(embedding.embedding), 768)

    def test_glossary_model(self):
        entry = VerseGlossaryEntry(
            phrase="யாதும்",
            english="all places / any town",
            modern_tamil="எல்லா ஊரும்",
            grammar="noun",
        )
        self.assertEqual(entry.phrase, "யாதும்")
        self.assertEqual(entry.english, "all places / any town")


if __name__ == "__main__":
    unittest.main()
