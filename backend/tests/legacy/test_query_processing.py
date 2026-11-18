"""
====================================================================================================
PURANANURU RAG - UNIT TEST: QUERY PROCESSOR V2
====================================================================================================

PURPOSE:
    Tests Query Processor V2 functionality (empty query validation, script classification for Tamil/Latin/Mixed,
    Thanglish heuristic detection, and automated transliteration integration).

EXECUTION ROLE:
    [Automated Test Module] - Unit test suite for app.rag.query_processing.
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

from app.rag.query_processing import ProcessedQuery, QueryProcessor


class TestQueryProcessor(unittest.TestCase):
    def setUp(self):
        self.processor = QueryProcessor()

    def test_tamil_script_query(self):
        query = "யாதும் ஊரே யாவரும் கேளிர்"
        result = self.processor.process(query)

        self.assertIsInstance(result, ProcessedQuery)
        self.assertEqual(result.original_query, query)
        self.assertEqual(result.normalized_query, "யாதும் ஊரே யாவரும் கேளிர்")
        self.assertEqual(result.script, "tamil")
        self.assertFalse(result.is_thanglish)

    def test_english_query(self):
        query = "What does Purananuru say about universal brotherhood?"
        result = self.processor.process(query)

        self.assertEqual(
            result.normalized_query,
            "What does Purananuru say about universal brotherhood?",
        )
        self.assertEqual(result.script, "latin")
        self.assertFalse(result.is_thanglish)

    def test_thanglish_query_1(self):
        query = "epdi kadhal piriva thanguvathu?"
        result = self.processor.process(query)

        self.assertEqual(result.script, "latin")
        self.assertTrue(result.is_thanglish)
        self.assertIsNotNone(result.transliterated_query)
        self.assertIn("காதல்", result.transliterated_query)

    def test_thanglish_query_2(self):
        query = "yaadhum oorey yaavarum kelir"
        result = self.processor.process(query)

        self.assertEqual(result.script, "latin")
        self.assertTrue(result.is_thanglish)
        self.assertEqual(result.transliterated_query, "யாதும் ஊரே யாவரும் கேளிர்")

    def test_mixed_script_query(self):
        query = "யாதும் oorey"
        result = self.processor.process(query)

        self.assertEqual(result.normalized_query, "யாதும் oorey")
        self.assertEqual(result.script, "mixed")
        self.assertTrue(result.is_thanglish)
        self.assertEqual(result.transliterated_query, "யாதும் ஊரே")

    def test_whitespace_normalization(self):
        query = "  யாதும்   ஊரே  "
        result = self.processor.process(query)

        self.assertEqual(result.normalized_query, "யாதும் ஊரே")
        self.assertEqual(result.script, "tamil")
        self.assertFalse(result.is_thanglish)

    def test_zero_width_character_stripping(self):
        query = "யாதும்\u200cஊரே"
        result = self.processor.process(query)

        self.assertEqual(result.normalized_query, "யாதும்ஊரே")
        self.assertEqual(result.script, "tamil")
        self.assertFalse(result.is_thanglish)

    def test_empty_query_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.processor.process("")

        with self.assertRaises(ValueError):
            self.processor.process("   ")

    def test_punctuation_and_numbers_only(self):
        query = "123 !!!"
        result = self.processor.process(query)

        self.assertEqual(result.normalized_query, "123 !!!")
        self.assertEqual(result.script, "unknown")
        self.assertFalse(result.is_thanglish)


if __name__ == "__main__":
    unittest.main()
