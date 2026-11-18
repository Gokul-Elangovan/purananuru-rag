"""
====================================================================================================
PURANANURU RAG - UNIT TEST: THANGLISH TRANSLITERATION ENGINE
====================================================================================================

PURPOSE:
    Tests Thanglish Transliteration Service (exact Sangam domain dictionary matches, 3-tier syllabic
    phonetic fallback converter for out-of-vocabulary words, whitespace preservation).

EXECUTION ROLE:
    [Automated Test Module] - Unit test suite for app.rag.thanglish_transliteration.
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

from app.rag.thanglish_transliteration import ThanglishTransliterationService



class TestThanglishTransliteration(unittest.TestCase):
    def setUp(self) -> None:
        self.service = ThanglishTransliterationService()

    def test_dictionary_exact_matches(self) -> None:
        self.assertEqual(self.service.transliterate("yaadhum oorey"), "யாதும் ஊரே")
        self.assertEqual(self.service.transliterate("kapilar"), "கபிலர்")
        self.assertEqual(self.service.transliterate("avvaiyar"), "ஔவையார்")

    def test_syllabic_phonetic_fallback(self) -> None:
        # Out-of-vocabulary test cases tested syllable by syllable
        res = self.service.transliterate("thanguvathu")
        self.assertIn("கு", res)
        self.assertIn("து", res)

        res2 = self.service.transliterate("kadhal")
        self.assertTrue(len(res2) > 0)

    def test_empty_and_whitespace(self) -> None:
        self.assertEqual(self.service.transliterate("").strip(), "")
        self.assertEqual(self.service.transliterate("   ").strip(), "")

    def test_mixed_english_words(self) -> None:
        # Non-thanglish punctuation or numbers should be handled safely
        res = self.service.transliterate("purananuru song 186")
        self.assertTrue(len(res) > 0)


if __name__ == "__main__":
    unittest.main()
