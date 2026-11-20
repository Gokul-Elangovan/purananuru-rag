"""
====================================================================================================
PURANANURU RAG - QUERY PROCESSOR V2
====================================================================================================

PURPOSE:
    Preprocesses, normalizes, detects script types (Tamil, Latin, Mixed), flags Thanglish queries,
    and triggers automated transliteration into native Tamil script.

EXECUTION ROLE:
    [Production Core Pipeline] - Query preprocessing & transliteration orchestration component.

TECHNIQUES & ALGORITHMS:
    - Unicode NFC Normalization: Standardizes character representations and strips zero-width spaces.
    - Script Classification: Examines Unicode character blocks (Tamil U+0B80–U+0BFF vs Latin U+0000–U+007F).
    - Thanglish Heuristic Classification: Keyword marker matching combined with script ratio analysis.
    - Thanglish Transliteration Engine: Delegates Romanized queries to ThanglishTransliterationService.

HOW IT WORKS:
    1. Validates and normalizes raw query string.
    2. Classifies script type (tamil, latin, mixed, unknown).
    3. Detects if Latin/Mixed query contains Thanglish vocabulary markers.
    4. Invokes ThanglishTransliterationService if query is flagged as Thanglish.
    5. Returns ProcessedQuery dataclass containing original, normalized, script, and transliterated fields.

LOGGING & ERROR TRACING:
    Logs processed query metrics and transliteration results to app.log.
====================================================================================================
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from app.utils.text_normalizer import normalize_text
from app.utils.logger import get_logger
from app.rag.thanglish_transliteration import ThanglishTransliterationService

logger = get_logger(__name__)


ScriptType = Literal["tamil", "latin", "mixed", "unknown"]

# Common Thanglish vocabulary markers and Tamil transliteration patterns
THANGLISH_KEYWORDS = {
    "epdi",
    "eppadi",
    "pathi",
    "pathiyana",
    "enna",
    "solranga",
    "solla",
    "solli",
    "sollu",
    "sollunga",
    "thanguvathu",
    "kadhal",
    "kadhalku",
    "piriva",
    "pirivu",
    "pirivai",
    "iruku",
    "irukku",
    "irukanga",
    "yaru",
    "yaaru",
    "yar",
    "yaadhum",
    "yaadum",
    "oorey",
    "oore",
    "paadal",
    "padal",
    "paattu",
    "pattu",
    "kavithai",
    "vanakkam",
    "varum",
    "varugathal",
    "nalla",
    "romba",
    "illai",
    "illa",
    "padi",
    "pudhu",
    "sangam",
    "thanglish",
    "purananuru",
    "purananooru",
    "thirukural",
    "agananuru",
}

# Phonetic patterns common in Tamil transliteration into Latin script
THANGLISH_PATTERNS = [
    r"\b\w+nga\b",       # Suffix -nga (solranga, pesunga, irukanga)
    r"\b\w+vathu\b",     # Suffix -vathu (thanguvathu, varuvathu)
    r"\b\w+thu\b",       # Suffix -thu (kadhalpirithu)
    r"\b\w+ku\b",        # Suffix -ku (kadhalku, ooruku)
    r"\b\w+lai\b",       # Suffix -lai (illai, kavalai)
    r"\b\w+zh\w*\b",     # Tamil special 'zh' letter (tamizhal, vazhthu)
]


@dataclass(frozen=True)
class ProcessedQuery:
    original_query: str
    normalized_query: str
    script: ScriptType
    is_thanglish: bool
    transliterated_query: str | None = None
    extracted_author: str | None = None
    extracted_thinai: str | None = None
    extracted_verse_number: int | None = None


class QueryProcessor:
    def __init__(self) -> None:
        self.transliteration_service = ThanglishTransliterationService()

        # Stem-based extraction maps matching PostgreSQL database values
        self.known_authors = {
            "avvaiyar": "ஒளவையார்",
            "auvaiyar": "ஒளவையார்",
            "ஔவையார்": "ஒளவையார்",
            "ஒளவையார்": "ஒளவையார்",
            "kapilar": "கபிலர்",
            "கபிலர்": "கபிலர்",
            "kudapulaviyanar": "குடபுலவி",
            "kudapulaviyanaar": "குடபுலவி",
            "குடபுலவியனார்": "குடபுலவி",
            "pisirandaiyar": "பிசிராந்தை",
            "pisiranthaiyar": "பிசிராந்தை",
            "பிசிராந்தையார்": "பிசிராந்தை",
            "பிசிராந்தையர்": "பிசிராந்தை",
            "kanyan poongundranar": "கணியன்",
            "kaniyan poongundranar": "கணியன்",
            "kaniyan": "கணியன்",
            "poongundranar": "கணியன்",
            "கணியன்": "கணியன்",
            "irumpidarthalaiyar": "இரும்பிடர்த்",
            "irumbidarthalaiyar": "இரும்பிடர்த்",
            "இரும்பிடர்த்தலையார்": "இரும்பிடர்த்",
            "kadalul maintha": "இளம்பெரு",
            "ilamperuvazhuthi": "இளம்பெரு",
            "கடலுள்": "இளம்பெரு",
            "muranchiyur": "முரஞ்சியூர்",
            "mudinagarayar": "முரஞ்சியூர்",
            "perunthevanar": "பெருந்தேவனார்",
            "பெருந்தேவனார்": "பெருந்தேவனார்",
        }

        self.known_thinais = {
            "puram": "புறம்",
            "புறம்": "புறம்",
            "vantchi": "வஞ்சி",
            "வஞ்சி": "வஞ்சி",
            "vanchi": "வஞ்சி",
            "paadan": "பாடண்", # Correct spelling is பாடாண்
            "padan": "பாடாண்",
            "பாடாண்": "பாடாண்",
            "tumbai": "தும்பை",
            "தும்பை": "தும்பை",
        }

    def _extract_verse_number(self, text: str) -> int | None:
        """Extract explicit verse number (e.g. 'Verse 18', 'Purananuru 2nd song', 'second poem', 'புறநானூறு 182')."""
        word_numbers = {
            "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
            "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
            "முதல்": 1, "முதலாம்": 1, "இரண்டாம்": 2, "இரண்டாவது": 2,
            "மூன்றாம்": 3, "மூன்றாவது": 3, "நான்காம்": 4, "நான்காவது": 4,
            "ஐந்தாம்": 5, "ஐந்தாவது": 5,
        }
        for word, val in word_numbers.items():
            if re.search(rf'\b{word}\s*(?:verse|song|poem|பாடல்|பாட்டு)\b', text, re.IGNORECASE):
                return val

        patterns = [
            r'\b(?:verse|song|poem|பாடல்|பாட்டு)\s*(?:no\.?|எண்)?\s*(\d{1,3})\b',
            r'\b(?:purananuru|புறநானூறு)\s*(\d{1,3})\b',
            r'\b(\d{1,3})\s*(?:st|nd|rd|th)?\s*(?:verse|song|poem|பாடல்|பாட்டு)\b',
            r'\b(\d{1,3})\s*(?:வது|ஆவது)\s*(?:பாடல்|பாட்டு)?\b',
        ]
        for p in patterns:
            m = re.search(p, text, re.IGNORECASE)
            if m:
                try:
                    num = int(m.group(1))
                    if 1 <= num <= 400:
                        return num
                except ValueError:
                    pass
        return None

    def process(self, query: str) -> ProcessedQuery:
        if query is None or not isinstance(query, str):
            raise ValueError("Query must be a non-empty string.")

        normalized = normalize_text(query)
        if not normalized:
            raise ValueError("Query cannot be empty or whitespace-only.")

        script = self._detect_script(normalized)
        is_thanglish = self._detect_thanglish(normalized, script)

        transliterated = None
        if is_thanglish or script == "mixed":
            transliterated = self.transliteration_service.transliterate(normalized)

        # Basic metadata extraction
        extracted_author = None
        extracted_thinai = None
        extracted_verse_number = self._extract_verse_number(query)

        lowered_q = query.lower()
        for k, v in self.known_authors.items():
            if k in lowered_q:
                extracted_author = v
                break

        for k, v in self.known_thinais.items():
            if k in lowered_q:
                extracted_thinai = v
                break

        logger.info(
            f"Processed query: '{query}' -> normalized: '{normalized}' | "
            f"script: {script} | is_thanglish: {is_thanglish} | transliterated: '{transliterated}' | "
            f"author: {extracted_author} | thinai: {extracted_thinai} | verse_number: {extracted_verse_number}"
        )

        return ProcessedQuery(
            original_query=query,
            normalized_query=normalized,
            script=script,
            is_thanglish=is_thanglish,
            transliterated_query=transliterated,
            extracted_author=extracted_author,
            extracted_thinai=extracted_thinai,
            extracted_verse_number=extracted_verse_number,
        )

    def _is_garbage_query(self, text: str) -> bool:
        """Return True if query has no meaningful content."""
        words = re.findall(r'\b[a-zA-Z\u0B80-\u0BFF]{2,}\b', text)
        return len(words) < 1

    def _detect_script(self, text: str) -> ScriptType:
        tamil_count = 0
        latin_count = 0

        for char in text:
            code = ord(char)
            # Tamil Unicode Block U+0B80 - U+0BFF
            if 0x0B80 <= code <= 0x0BFF:
                tamil_count += 1
            # Basic Latin A-Z, a-z and Latin Extensions U+00C0 - U+024F
            elif (
                (0x0041 <= code <= 0x005A)
                or (0x0061 <= code <= 0x007A)
                or (0x00C0 <= code <= 0x024F)
            ):
                latin_count += 1

        if tamil_count > 0 and latin_count == 0:
            return "tamil"
        elif latin_count > 0 and tamil_count == 0:
            return "latin"
        elif tamil_count > 0 and latin_count > 0:
            return "mixed"
        else:
            return "unknown"

    def _detect_thanglish(self, text: str, script: ScriptType) -> bool:
        if script not in ("latin", "mixed"):
            return False

        words_list = [w for w in re.findall(r'\b\w+\b', text.lower())]
        if not words_list:
            return False

        lowercased = text.lower()
        words = set(words_list)

        # Check explicit keyword matches
        matching_keywords = words.intersection(THANGLISH_KEYWORDS)

        # Exclude queries where 'purananuru' or 'sangam' is the ONLY matching token in an otherwise plain English query
        # e.g., "what does purananuru say about universal brotherhood?"
        meaningful_thanglish_matches = {
            w for w in matching_keywords if w not in ("purananuru", "purananooru", "sangam")
        }

        # Check if this is an English query that happens to quote a Tamil phrase or title
        ENGLISH_INDICATORS = {
            "what", "why", "how", "who", "when", "where", "which", "is", "are", "was", "were",
            "the", "does", "did", "do", "in", "on", "at", "by", "for", "with", "about",
            "tell", "me", "give", "explain", "describe", "according", "to", "between",
            "relationship", "concept", "philosophical", "king", "poet", "verse", "song",
            "meaning", "advice", "reason", "world", "food", "water", "land", "life", "and", "or",
            "exist", "state", "say", "true", "false", "have", "has", "had"
        }
        english_count = sum(1 for w in words_list if w in ENGLISH_INDICATORS)
        if english_count >= 3 and english_count > len(meaningful_thanglish_matches):
            return False

        # Any explicit Thanglish vocabulary word (e.g. yaadhum, oorey, kadhal, pirivu, epdi)
        if len(meaningful_thanglish_matches) >= 1:
            return True

        # Check phonetic regex patterns
        for pattern in THANGLISH_PATTERNS:
            for word in words:
                if word in ("with", "both", "through", "length", "month", "south", "north", "nothing", "anything", "about"):
                    continue
                if re.search(pattern, word):
                    return True

        # If mixed script with Latin words alongside Tamil, treat as Thanglish/mixed intent
        if script == "mixed" and any(re.search(r"[a-zA-Z]", w) for w in words):
            return True

        return False
