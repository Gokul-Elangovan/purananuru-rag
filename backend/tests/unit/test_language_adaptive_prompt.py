"""
====================================================================================================
PURANANURU RAG - UNIT TEST: LANGUAGE-ADAPTIVE PROMPT GENERATION
====================================================================================================

PURPOSE:
    Verifies that the LLM generation layer accurately detects language style (Tamil, English, Thanglish)
    and dynamically injects target language directives into the user prompt.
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

from app.llm.llm_service import _detect_language_mode, _get_language_directive, _build_user_prompt
from app.rag.query_processing import QueryProcessor


class TestLanguageAdaptivePrompt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qp = QueryProcessor()
        cls.sample_verse = {
            "verse_number": 192,
            "title": "யாதும் ஊரே",
            "poet": "கணியன் பூங்குன்றனார்",
            "thinai": "பொதுவியல்",
            "thurai": "பொருண்மொழிக் காஞ்சி",
            "text_original": "யாதும் ஊரே யாவரும் கேளிர்...",
            "explanation_tamil": "எல்லா ஊரும் எம் ஊர், எல்லா மக்களும் எம் உறவினர்...",
            "explanation_english": "To us all towns are one, all humans our kin...",
        }

    def test_tamil_query_prompt(self):
        query = "யாதும் ஊரே பாடல் விளக்கம் என்ன?"
        processed = self.qp.process(query)
        meta = {
            "script": processed.script,
            "is_thanglish": processed.is_thanglish,
            "transliterated": processed.transliterated_query,
        }
        mode = _detect_language_mode(query, meta)
        self.assertEqual(mode, "tamil")

        prompt = _build_user_prompt(query, self.sample_verse, query_meta=meta)
        self.assertIn("LANGUAGE & STYLE DIRECTIVE: TAMIL", prompt)
        self.assertIn("பாடல் <number>", prompt)
        self.assertIn("USER QUESTION:\n" + query, prompt)

    def test_english_query_prompt(self):
        query = "What does Purananuru say about universal brotherhood?"
        processed = self.qp.process(query)
        meta = {
            "script": processed.script,
            "is_thanglish": processed.is_thanglish,
            "transliterated": processed.transliterated_query,
        }
        mode = _detect_language_mode(query, meta)
        self.assertEqual(mode, "english")

        prompt = _build_user_prompt(query, self.sample_verse, query_meta=meta)
        self.assertIn("LANGUAGE & STYLE DIRECTIVE: ENGLISH", prompt)
        self.assertIn("Verse <number>", prompt)
        self.assertIn("USER QUESTION:\n" + query, prompt)

    def test_thanglish_query_prompt(self):
        query = "yaadhum oorey pathi enna solranga bro?"
        processed = self.qp.process(query)
        meta = {
            "script": processed.script,
            "is_thanglish": processed.is_thanglish,
            "transliterated": processed.transliterated_query,
        }
        mode = _detect_language_mode(query, meta)
        self.assertEqual(mode, "thanglish")

        prompt = _build_user_prompt(query, self.sample_verse, query_meta=meta)
        self.assertIn("LANGUAGE & STYLE DIRECTIVE: THANGLISH", prompt)
        self.assertIn("Conversational Tamil + English", prompt)
        self.assertIn("USER QUESTION:\n" + query, prompt)

    def test_fallback_heuristic_without_meta(self):
        # When query_meta is None, fallback heuristics should still work
        mode_ta = _detect_language_mode("கபிலர் பாடிய பாடல்")
        self.assertEqual(mode_ta, "tamil")

        mode_th = _detect_language_mode("epdi kadhal piriva thanguvathu?")
        self.assertEqual(mode_th, "thanglish")

        mode_en = _detect_language_mode("Tell me about kings in Sangam age")
        self.assertEqual(mode_en, "english")


if __name__ == "__main__":
    unittest.main()
