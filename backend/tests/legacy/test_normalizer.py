"""
====================================================================================================
PURANANURU RAG - UNIT TEST: TEXT NORMALIZER
====================================================================================================

PURPOSE:
    Tests text normalizer functionality (Unicode NFC normalization, zero-width character stripping,
    whitespace collapsing, empty input handling).

EXECUTION ROLE:
    [Automated Test Module] - Unit test suite for app.utils.text_normalizer.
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

from app.utils.text_normalizer import normalize_text, normalize_list



class TestTextNormalizer(unittest.TestCase):
    def test_unicode_nfc_normalization(self):
        # NFD vs NFC decomposed forms
        text_nfd = "யாதும்‌"  # contains U+200C
        normalized = normalize_text(text_nfd)
        self.assertNotIn("\u200c", normalized)

    def test_whitespace_collapsing(self):
        text = "  யாதும்    ஊரே   யாவரும்   கேளிர்  "
        normalized = normalize_text(text)
        self.assertEqual(normalized, "யாதும் ஊரே யாவரும் கேளிர்")

    def test_empty_and_none_input(self):
        self.assertIsNone(normalize_text(None))
        self.assertEqual(normalize_text(""), "")
        self.assertEqual(normalize_text("   "), "")

    def test_normalize_list(self):
        items = ["  யாதும்  ", None, "   ", "  ஊரே  "]
        result = normalize_list(items)
        self.assertEqual(result, ["யாதும்", "ஊரே"])


if __name__ == "__main__":
    unittest.main()
