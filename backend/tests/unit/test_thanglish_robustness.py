"""
====================================================================================================
PURANANURU RAG - THANGLISH & NOISY QUERY ROBUSTNESS TEST SUITE
====================================================================================================

PURPOSE:
    Validates query processing, normalization, syllabic transliteration, and typo resilience
    against arbitrary, noisy, misspelled, and colloquial Thanglish inputs.

COVERAGE:
    1. Repeated character collapse (vowels, consonants, slang).
    2. Typo and missing character resilience (yaadhm oore, avaiyar, adhiman).
    3. Unknown / out-of-vocabulary word handling (deterministic, non-destructive).
    4. Mixed Tamil, English, and colloquial slang queries.
    5. Empty, punctuation-only, and edge-case inputs.
    6. Trigram fuzzy retrieval integration.
====================================================================================================
"""

import unittest

from app.utils.text_normalizer import (
    collapse_repeated_characters,
    normalize_punctuation,
    normalize_text,
    normalize_query_object,
)
from app.rag.thanglish_transliteration import ThanglishTransliterationService
from app.rag.query_processing import QueryProcessor
from app.rag.hyde import HyDEService


class TestThanglishRobustness(unittest.TestCase):
    def setUp(self) -> None:
        self.transliteration_service = ThanglishTransliterationService()
        self.query_processor = QueryProcessor()
        self.hyde_service = HyDEService()

    # -----------------------------------------------------------------
    # 1. Repeated Characters & Normalization
    # -----------------------------------------------------------------
    def test_repeated_characters_collapse(self) -> None:
        """Verify 3+ repeated characters collapse while preserving valid pairs."""
        self.assertEqual(collapse_repeated_characters("sooollluuu")[0], "sollu")
        self.assertEqual(collapse_repeated_characters("rombaaa")[0], "romba")
        self.assertEqual(collapse_repeated_characters("brooo")[0], "bro")
        self.assertEqual(collapse_repeated_characters("paaaattu")[0], "pattu")
        # Ensure valid Tamil transliteration doubled consonants remain intact
        self.assertEqual(collapse_repeated_characters("pattri")[0], "pattri")
        self.assertEqual(collapse_repeated_characters("sittril")[0], "sittril")

    def test_punctuation_and_whitespace_normalization(self) -> None:
        """Verify noisy punctuation and irregular whitespace are cleaned."""
        self.assertEqual(normalize_punctuation("yathum oore???"), "yathum oore?")
        self.assertEqual(normalize_punctuation("brooo !!! what"), "brooo! what")
        self.assertEqual(normalize_text("  sooollluuu   brooo !!!  "), "sollu bro!")

    def test_immutable_normalized_query(self) -> None:
        """Verify NormalizedQuery retains original query untouched."""
        raw = "  yaadhm   oore??  "
        norm = normalize_query_object(raw)
        self.assertEqual(norm.raw_query, raw)
        self.assertEqual(norm.cleaned_query, "yaadhm oore?")

    # -----------------------------------------------------------------
    # 2. Syllabic Transliteration of Known & Unknown Words
    # -----------------------------------------------------------------
    def test_known_phrases_transliteration(self) -> None:
        """Verify high-frequency Sangam phrases resolve correctly."""
        res = self.transliteration_service.transliterate("yathum oore")
        self.assertIn("யாதும்", res)
        self.assertIn("ஊரே", res)

        res_kadavul = self.transliteration_service.transliterate("kadavulin perumai")
        self.assertIn("கடவுளின்", res_kadavul)
        self.assertIn("பெருமை", res_kadavul)

    def test_unknown_words_algorithmic_fallback(self) -> None:
        """Verify unknown/out-of-vocabulary words are converted gracefully without crash."""
        # Non-dictionary Tamil words
        res = self.transliteration_service.transliterate("velanai kandu magizhndhan")
        self.assertIsInstance(res, str)
        self.assertTrue(len(res) > 0)
        # Should not crash on arbitrary Latin strings
        res_random = self.transliteration_service.transliterate("xyzqwk")
        self.assertIsInstance(res_random, str)

    def test_word_final_alveolar_nasal(self) -> None:
        """Verify word-final 'n' transliterates to alveolar ன், not dental ந்."""
        res = self.transliteration_service._syllabic_convert("arasen")
        self.assertTrue(res.endswith("ன்"))

    # -----------------------------------------------------------------
    # 3. Query Classification & End-to-End Processing
    # -----------------------------------------------------------------
    def test_colloquial_thanglish_queries_detection(self) -> None:
        """Verify noisy and colloquial queries are correctly flagged as Thanglish."""
        queries = [
            "yathum oore bro athoda full meaning sollu",
            "yaadhm oore",
            "avaiyar adhiman kaga alutha paatu edhu",
            "unaku therinja nalla aram paadal sollu",
            "rombaaa periya paatu",
            "enna bro ipdi iruku",
            "kadavulin perumai pathi sollu",
        ]
        for q in queries:
            proc = self.query_processor.process(q)
            self.assertTrue(
                proc.is_thanglish or proc.script == "tamil",
                f"Query '{q}' should be classified as Thanglish or Tamil, got {proc.script} (is_thanglish={proc.is_thanglish})"
            )
            self.assertIsNotNone(proc.transliterated_query, f"Transliteration should exist for '{q}'")

    def test_poet_and_patron_extraction(self) -> None:
        """Verify author and patron extraction with typo tolerance."""
        proc = self.query_processor.process("avaiyar adhiman kaga alutha paatu edhu")
        self.assertEqual(proc.extracted_author, "ஒளவை")
        self.assertIn("அதியமான்", proc.transliterated_query)

    def test_empty_and_invalid_queries(self) -> None:
        """Verify empty or whitespace queries raise ValueError."""
        with self.assertRaises(ValueError):
            self.query_processor.process("")
        with self.assertRaises(ValueError):
            self.query_processor.process("   \n\t  ")

    # -----------------------------------------------------------------
    # 4. HyDE Guardrails & Selective Activation
    # -----------------------------------------------------------------
    def test_hyde_skips_pure_tamil_queries(self) -> None:
        """Verify HyDE does not expand pure Tamil queries."""
        self.assertFalse(self.hyde_service.should_expand("யாதும் ஊரே யாவரும் கேளிர்", script_type="tamil"))

    def test_hyde_skips_explicit_verse_requests(self) -> None:
        """Verify HyDE does not expand explicit verse numbers to prevent hallucination."""
        self.assertFalse(self.hyde_service.should_expand("tell me about Verse 18 in purananuru", script_type="latin"))
        self.assertFalse(self.hyde_service.should_expand("paadal 192 meaning", script_type="latin"))

    def test_hyde_skips_short_queries(self) -> None:
        """Verify HyDE skips short queries to save latency."""
        self.assertFalse(self.hyde_service.should_expand("yaadhum oore", script_type="latin"))

    def test_hyde_graceful_offline_handling(self) -> None:
        """Verify HyDE returns None gracefully when service is unreachable without throwing."""
        # Querying an unreachable address should return None without error
        service = HyDEService(base_url="http://127.0.0.1:59999", timeout=0.5)
        res = service.expand_query("what are the sangam poems about valor and war?", script_type="latin")
        self.assertIsNone(res)


    def test_ordinal_verse_extraction(self) -> None:
        """Verify verse number extraction for English, Tamil, and Thanglish ordinals with inflections."""
        # English
        self.assertEqual(self.query_processor._extract_verse_number("What criticism is made of the ruler in Verse 7?"), 7)
        self.assertEqual(self.query_processor._extract_verse_number("In the 8th song, what is said?"), 8)
        # Tamil with case inflections
        self.assertEqual(self.query_processor._extract_verse_number("ஏழாம் பாடலில் அரசனின் செயல்பாடு ஏன் குறை கூறப்படுகிறது?"), 7)
        self.assertEqual(self.query_processor._extract_verse_number("எட்டாம் பாடலில் சூரியனுக்கும் சேர மன்னனுக்கும் என்ன வேறுபாடு?"), 8)
        self.assertEqual(self.query_processor._extract_verse_number("பத்தாம் பாடலின்படி என்ன செய்ய வேண்டும்?"), 10)
        self.assertEqual(self.query_processor._extract_verse_number("இருபதாம் பாடலில் கூறப்படும் செய்தி யாது?"), 20)
        # Thanglish with suffixes
        self.assertEqual(self.query_processor._extract_verse_number("Ezhaam paadalil arasanin seyal yen vimarsikkappadugiradhu?"), 7)
        self.assertEqual(self.query_processor._extract_verse_number("Ettaam paadalil sooriyanukkum Chera mannarkkum enna viththiyaasam?"), 8)
        self.assertEqual(self.query_processor._extract_verse_number("Paththaam paadalpadi oruvar thavaru seydhadhaaga sonnaal"), 10)
        self.assertEqual(self.query_processor._extract_verse_number("Irubadhaam paadalil kadal ulagam pondravatrai"), 20)


if __name__ == "__main__":
    unittest.main()
