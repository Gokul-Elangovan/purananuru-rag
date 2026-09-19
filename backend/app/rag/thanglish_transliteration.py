"""
====================================================================================================
PURANANURU RAG - THANGLISH TRANSLITERATION ENGINE
====================================================================================================

PURPOSE:
    Transliterates Romanized Tamil (Thanglish) queries into native Tamil script (e.g. "yaadhum oorey" -> "யாதும் ஊரே").
    Supports Sangam literature domain vocabulary and out-of-vocabulary (OOV) words.

EXECUTION ROLE:
    [Production Core Pipeline] - Transliteration service for Thanglish user search queries.

TECHNIQUES & ALGORITHMS:
    - 2-Tier Hybrid Architecture:
      1. Sangam Domain Dictionary: High-precision exact word mappings for poets (kapilar, avvaiyar),
         thinai/thurai terms, and quotes.
      2. Syllabic Phonetic Rule Engine: Greedy maximal prefix matching over sorted consonant-vowel
         (uyirmey) combination tables for out-of-vocabulary (OOV) words.

HOW IT WORKS:
    1. Normalizes input text and tokenizes into words and delimiters.
    2. For each Latin word token, checks exact match in Sangam Dictionary.
    3. If missing from dictionary, applies _syllabic_convert():
       - Matches independent vowels at word start.
       - Matches longest consonant-vowel combinations (digraphs like "thang", "zh", "ch" first).
       - Matches pure consonants with pulli for trailing letters.
    4. Recombines transliterated Tamil tokens and returns resulting Tamil script string.

LOGGING & ERROR TRACING:
    Logs input query and transliterated output to app.log.
====================================================================================================
"""


from __future__ import annotations

import re
from app.utils.logger import get_logger
from app.utils.text_normalizer import normalize_text

logger = get_logger(__name__)

# -----------------------------------------------------------------------------
# 1. Sangam Domain & Common Vocabulary Dictionary
# High-precision exact word mappings for Sangam literature terms
# -----------------------------------------------------------------------------
SANAGAM_DICTIONARY: dict[str, str] = {
    # Key phrases & universal quotes
    "yaadhum": "யாதும்",
    "yaadum": "யாதும்",
    "yathum": "யாதும்",
    "oorey": "ஊரே",
    "oore": "ஊரே",
    "yaavarum": "யாவரும்",
    "yavarum": "யாவரும்",
    "kelir": "கேளிர்",
    "kélir": "கேளிர்",
    "theethum": "தீதும்",
    "thithum": "தீதும்",
    "nandrum": "நன்றும்",
    "pirarthara": "பிறர்தர",
    "vaaraa": "வாரா",
    "varaa": "வாரா",
    "muthee": "முத்தீ",
    "mutthi": "முத்தீ",

    # Sangam Books & Domain Terms
    "purananuru": "புறநானூறு",
    "purananooru": "புறநானூறு",
    "puram": "புறம்",
    "agananuru": "அகநானூறு",
    "agam": "அகம்",
    "thirukural": "திருக்குறள்",
    "kural": "க்குறள்",
    "sangam": "சங்கம்",
    "paadal": "பாடல்",
    "padal": "பாடல்",
    "paattu": "பாட்டு",
    "pattu": "பாட்டு",
    "kavithai": "கவிதை",
    "thinai": "திணை",
    "thurai": "த்துறை",

    # Poets & Kings
    "kapilar": "கபிலர்",
    "avvaiyar": "ஔவையார்",
    "avvai": "ஔவை",
    "kaniyan": "கனியன்",
    "poothanar": "பூதனார்",
    "paranar": "பரணர்",
    "nakkeerar": "நக்கீரர்",
    "pisiranthaiyar": "பிசிராந்தையார்",
    "kopperuncholan": "கோப்பெருஞ்சோழன்",
    "karikalan": "கரிகாலன்",
    "nedunchezhiyan": "நெடுஞ்செழியன்",
    "athyamaan": "அதியமான்",

    # Thinai Names
    "kurinji": "குறிஞ்சி",
    "mullai": "முல்லை",
    "marutham": "மருதம்",
    "martham": "மருதம்",
    "neithal": "நெய்தல்",
    "palai": "பாலை",
    "podhuviyal": "பொதுவியல்",
    "vanchi": "வஞ்சி",
    "kanchi": "காஞ்சி",
    "tumbai": "தும்பை",
    "vetchi": "வெட்சி",
    "karanthai": "கரந்தை",
    "ulinai": "உழிஞை",
    "nochi": "நொச்சி",
    "paataan": "பாடாண்",

    # Common Thanglish query verbs & nouns
    "epdi": "எப்படி",
    "eppadi": "எப்படி",
    "pathi": "பற்றி",
    "pathiyana": "பற்றியான",
    "enna": "என்ன",
    "solranga": "சொல்கிறார்கள்",
    "solla": "சொல்ல",
    "solli": "சொல்லி",
    "sollu": "சொல்லு",
    "sollunga": "சொல்லுங்கள்",
    "thanguvathu": "தாங்குவது",
    "kadhal": "காதல்",
    "kadhalku": "காதலுக்கு",
    "piriva": "பிரிவை",
    "pirivu": "பிரிவு",
    "pirivai": "பிரிவை",
    "iruku": "இருக்கிறது",
    "irukku": "இருக்கிறது",
    "irukanga": "இருக்கிறார்கள்",
    "yaru": "யார்",
    "yaaru": "யார்",
    "yar": "யார்",
    "nalla": "நல்ல",
    "romba": "ரொம்ப",
    "illai": "இல்லை",
    "illa": "இல்லை",
    "pudhu": "புது",
    "vanakkam": "வணக்கம்",
    "veeram": "வீரம்",
    "kodai": "கொடை",
    "mannan": "மன்னன்",
    "kudimakkal": "குடிமக்கள்",
}

# -----------------------------------------------------------------------------
# 2. Syllabic Phonetic Mapping Tables (For OOV Words)
# Sorted by length (descending) so multi-char patterns (digraphs) match first.
# -----------------------------------------------------------------------------

# Independent Vowels at word start
INDEPENDENT_VOWELS: list[tuple[str, str]] = [
    ("aai", "ஆய்"),
    ("aau", "ஆவ்"),
    ("aaw", "ஆவ்"),
    ("aae", "ஆயே"),
    ("aay", "ஆய்"),
    ("aah", "ஆ"),
    ("aam", "ஆம்"),
    ("aan", "ஆன்"),
    ("aar", "ஆர்"),
    ("aaw", "ஆவ்"),
    ("aaz", "ஆழ்"),
    ("aai", "ஆய்"),
    ("aae", "ஆயே"),
    ("aai", "ஆய்"),

    ("aa", "ஆ"),
    ("a:", "ஆ"),
    ("ee", "ஈ"),
    ("ii", "ஈ"),
    ("oo", "ஊ"),
    ("uu", "ஊ"),
    ("ae", "ஏ"),
    ("ea", "ஏ"),
    ("ai", "ஐ"),
    ("oa", "ஓ"),
    ("au", "ஔ"),
    ("ou", "ஔ"),

    ("a", "அ"),
    ("i", "இ"),
    ("u", "உ"),
    ("e", "எ"),
    ("o", "ஒ"),
]

# Dependent Vowel Signs (Uyirmey suffixes)
VOWEL_SIGNS: list[tuple[str, str]] = [
    ("aai", "ாய்"),
    ("aau", "ாவ்"),
    ("aaw", "ாவ்"),
    ("aae", "ாயே"),
    ("aay", "ாய்"),
    ("aa", "ா"),
    ("ee", "ீ"),
    ("ii", "ீ"),
    ("oo", "ூ"),
    ("uu", "ூ"),
    ("ae", "ே"),
    ("ea", "ே"),
    ("ai", "ை"),
    ("oa", "ோ"),
    ("au", "ௌ"),
    ("ou", "ௌ"),
    ("a", ""),
    ("i", "ி"),
    ("u", "ு"),
    ("e", "ெ"),
    ("o", "ொ"),
]

# Consonant Mappings (Pure Consonants with pulli `்` by default)
# Digraphs MUST appear before single letters.
CONSONANTS: list[tuple[str, str]] = [
    ("zh", "ழ்"),
    ("th", "த்"),
    ("dh", "த்"),
    ("ch", "ச்"),
    ("sh", "ஷ்"),
    ("nj", "ஞ்"),
    ("ng", "ங்"),
    ("nk", "ங்க்"),
    ("nd", "ந்த்"),
    ("np", "என்ப"),
    ("mb", "ம்ப"),
    ("nt", "ண்ட்"),
    ("rr", "ற்"),
    ("nn", "ன்"),
    ("ll", "ல்"),

    ("k", "க்"),
    ("g", "க்"),
    ("c", "ச்"),
    ("j", "ஜ்"),
    ("t", "ட்"),
    ("d", "ட்"),
    ("N", "ண்"),
    ("n", "ந்"),
    ("p", "ப்"),
    ("b", "ப்"),
    ("m", "ம்"),
    ("y", "ய்"),
    ("r", "ர்"),
    ("l", "ல்"),
    ("v", "வ்"),
    ("w", "வ்"),
    ("L", "ள்"),
    ("R", "ற்"),
    ("s", "ஸ்"),
    ("h", "ஹ்"),
]

# Build COMBINED Consonant + Vowel Syllabic Table
# E.g. ("thaa", "தா"), ("thi", "தி"), ("thu", "து")
SYLLABIC_TABLE: list[tuple[str, str]] = []

for c_lat, c_tam in CONSONANTS:
    base_c = c_tam[:-1]  # Remove pulli `்`
    for v_lat, v_sign in VOWEL_SIGNS:
        combo_lat = c_lat + v_lat
        combo_tam = base_c + v_sign
        SYLLABIC_TABLE.append((combo_lat, combo_tam))

# Sort syllabic patterns by length in descending order
SYLLABIC_TABLE.sort(key=lambda x: len(x[0]), reverse=True)


class ThanglishTransliterationService:
    """
    Service providing domain-aware Thanglish to Tamil script transliteration.
    """

    def transliterate_word(self, word: str) -> str:
        """
        Transliterate a single Thanglish word into Tamil script.
        First checks Sangam dictionary, then falls back to syllabic rule engine.
        """
        clean_word = word.lower().strip()
        if not clean_word:
            return word

        # 1. Exact Dictionary Match
        if clean_word in SANAGAM_DICTIONARY:
            return SANAGAM_DICTIONARY[clean_word]

        # 2. Fallback: Syllabic Rule Converter for OOV Words
        return self._syllabic_convert(clean_word)

    def transliterate(self, text: str) -> str:
        """
        Transliterate a full query string from Thanglish to Tamil script.
        """
        normalized = normalize_text(text)
        if not normalized:
            return text

        tokens = re.split(r"(\s+)", normalized)
        transliterated_tokens = []

        for token in tokens:
            if not token.strip():
                transliterated_tokens.append(token)
            elif re.match(r"^[a-zA-Z]+$", token):
                transliterated_tokens.append(self.transliterate_word(token))
            else:
                transliterated_tokens.append(token)

        result = "".join(transliterated_tokens)
        logger.info(f"Thanglish Transliteration: '{text}' -> '{result}'")
        return result

    def _syllabic_convert(self, word: str) -> str:
        """
        Rule-based phonetic syllabic converter for out-of-vocabulary Latin words.
        """
        i = 0
        result = []
        n = len(word)

        while i < n:
            matched = False

            # If at start of word (or after non-letter), check independent vowels
            if i == 0:
                for v_lat, v_tam in INDEPENDENT_VOWELS:
                    if word.startswith(v_lat, i):
                        result.append(v_tam)
                        i += len(v_lat)
                        matched = True
                        break
                if matched:
                    continue

            # Check combined Syllabic (Consonant + Vowel) table
            for combo_lat, combo_tam in SYLLABIC_TABLE:
                if word.startswith(combo_lat, i):
                    result.append(combo_tam)
                    i += len(combo_lat)
                    matched = True
                    break

            if matched:
                continue

            # Check Pure Consonants
            for c_lat, c_tam in CONSONANTS:
                if word.startswith(c_lat, i):
                    result.append(c_tam)
                    i += len(c_lat)
                    matched = True
                    break

            if matched:
                continue

            # Check Single Independent Vowels in middle
            for v_lat, v_tam in INDEPENDENT_VOWELS:
                if word.startswith(v_lat, i):
                    result.append(v_tam)
                    i += len(v_lat)
                    matched = True
                    break

            if not matched:
                result.append(word[i])
                i += 1

        return "".join(result)
