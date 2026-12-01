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
    "paatu": "பாட்டு",
    "pattu": "பாட்டு",
    "patu": "பாட்டு",
    "kavithai": "கவிதை",
    "thinai": "திணை",
    "thurai": "த்துறை",

    # Poets & Kings
    "kapilar": "கபிலர்",
    "avvaiyar": "ஔவையார்",
    "avvai": "ஔவை",
    "avaiyar": "ஔவையார்",
    "avai": "ஔவை",
    "kaniyan": "கனியன்",
    "poothanar": "பூதனார்",
    "paranar": "பரணர்",
    "nakkeerar": "நக்கீரர்",
    "pisiranthaiyar": "பிசிராந்தையார்",
    "kopperuncholan": "கோப்பெருஞ்சோழன்",
    "karikalan": "கரிகாலன்",
    "nedunchezhiyan": "நெடுஞ்செழியன்",
    "athyamaan": "அதியமான்",
    "adhiyamaan": "அதியமான்",
    "adhiman": "அதியமான்",
    "kavarpendu": "காவற்பெண்டு",
    "cheraman": "சேரமான்",
    "kanaikkal": "கணைக்கால்",
    "irumporai": "இரும்பொறை",
    "mosikeeranar": "மோசிகீரனார்",
    "perunchotru": "பெருஞ்சோற்று",
    "uthiyan": "உதியன்",
    "cheralathan": "சேரலாதன்",
    "cheralathanukku": "சேரலாதனுக்கு",
    "pandiyan": "பாண்டியன்",
    "arivudai": "அறிவுடை",
    "nambi": "நம்பி",

    # Sangam phrases & vocabulary
    "sittril": "சிற்றில்",
    "natthoon": "நற்றூண்",
    "pattri": "பற்றி",
    "yaandu": "யாண்டு",
    "ulan": "உளன்",
    "aayinum": "ஆயினும்",
    "ariyen": "அறியேன்",
    "sellalam": "செல்லலம்",
    "oru": "ஒரு",
    "naal": "நாள்",
    "iru": "இரு",
    "nellum": "நெல்லும்",
    "uyirandre": "உயிரன்றே",
    "neerum": "நீரும்",
    "uyirthe": "உயிர்த்தே",
    "malarthalai": "மலர்தலை",
    "ulagam": "உலகம்",
    "chiraiyil": "சிறையில்",
    "chirai": "சிறை",
    "naraiyilavaadhal": "நரையிலவாதல்",
    "narai": "நரை",
    "illathathukku": "இல்லாததற்கு",
    "padaippu": "படைப்பு",
    "padaitthu": "படைத்து",
    "aram": "அறம்",
    "kadavul": "கடவுள்",
    "kadavulin": "கடவுளின்",
    "perumai": "பெருமை",
    "therinja": "தெரிந்த",
    "theriyuma": "தெரியுமா",
    "unaku": "உனக்கு",
    "enakku": "எனக்கு",
    "alutha": "அழுத",
    "azhutha": "அழுத",
    "arasan": "அரசன்",
    "thalaivan": "தலைவன்",
    "thalaivi": "தலைவி",
    "thai": "தாய்",
    "thanthai": "தந்தை",
    "magan": "மகன்",
    "magal": "மகள்",
    "edhu": "எது",
    "ethu": "எது",
    "kaga": "காக",
    "anbu": "அன்பு",
    "veeran": "வீரன்",
    "thambi": "தம்பி",
    "annan": "அண்ணன்",
    "akkal": "அக்கா",
    "oor": "ஊர்",
    "nadu": "நாடு",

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
    "paththi": "பற்றி",
    "pathiyana": "பற்றியான",
    "enna": "என்ன",
    "solranga": "சொல்கிறார்கள்",
    "solra": "சொல்லும்",
    "soldrar": "சொல்கிறார்",
    "sonna": "சொன்ன",
    "solla": "சொல்ல",
    "solli": "சொல்லி",
    "sollu": "சொல்லு",
    "sollunga": "சொல்லுங்கள்",
    "thanguvathu": "தாங்குவது",
    "kadhal": "காதல்",
    "kaadhal": "காதல்",
    "kaadhalai": "காதலை",
    "kadhalku": "காதலுக்கு",
    "piriva": "பிரிவை",
    "pirivu": "பிரிவு",
    "pirivai": "பிரிவை",
    "iruku": "இருக்கிறது",
    "irukku": "இருக்கிறது",
    "irukanga": "இருக்கிறார்கள்",
    "irundha": "இருந்தால்",
    "irundhaal": "இருந்தால்",
    "irukkum": "இருக்கும்",
    "yaru": "யார்",
    "yaaru": "யார்",
    "yar": "யார்",
    "nalla": "நல்ல",
    "nallavargal": "நல்லவர்கள்",
    "nandraaga": "நன்றாக",
    "romba": "ரொம்ப",
    "illai": "இல்லை",
    "illa": "இல்லை",
    "illaadhavargalukku": "இல்லாதவர்களுக்கு",
    "illaadhavarku": "இல்லாதவர்க்கு",
    "pudhu": "புது",
    "vanakkam": "வணக்கம்",
    "veeram": "வீரம்",
    "veera": "வீர",
    "veerargalukku": "வீரர்களுக்கு",
    "kodai": "கொடை",
    "eekai": "ஈகை",
    "mannan": "மன்னன்",
    "arasanukku": "அரசனுக்கு",
    "arasanin": "அரசனின்",
    "arasargitta": "அரசரிடம்",
    "kudimakkal": "குடிமக்கள்",
    "makkal": "மக்கள்",
    "makkalukku": "மக்களுக்கு",
    "paadalgal": "பாடல்கள்",
    "paadina": "பாடிய",
    "paadinavaru": "பாடியவர்",
    "paatu": "பாட்டு",
    "vetri": "வெற்றி",
    "nilaitha": "நிலைத்த",
    "pugazh": "புகழ்",
    "varum": "வரும்",
    "varumai": "வறுமை",
    "varumaiyai": "வறுமையை",
    "varumaiyaiyum": "வறுமையையும்",
    "pulavar": "புலவர்",
    "pulavarin": "புலவரின்",
    "pulavargalukum": "புலவர்களுக்கும்",
    "pulavargalukkum": "புலவர்களுக்கும்",
    "nadukal": "நடுகல்",
    "nattuvaanga": "நடுவார்கள்",
    "yaanai": "யானை",
    "yaanaiyai": "யானையை",
    "sengol": "செங்கோல்",
    "needhi": "நீதி",
    "karunai": "கருணை",
    "maranam": "மரணம்",
    "adaindha": "அடைந்த",
    "veezhthi": "வீழ்த்தி",
    "thuyaram": "துயரம்",
    "theertha": "தீர்த்த",
    "theerkkanum": "தீர்க்க வேண்டும்",
    "pannan": "பண்ணன்",
    "sirukudi": "சிறுகுடி",
    "kizhan": "கிழான்",
    "ezhiniyathan": "எழினியாதன்",
    "nariveruthalaiyar": "நரிவெரூஉத்தலையார்",
    "nakkannaiyar": "நக்கண்ணையார்",
    "karikizhar": "காரிகழோர்",
    "kovur": "கோவூர்",
    "kizhar": "கிழார்",
    "alathur": "ஆலத்தூர்",
    "mudukannan": "முதுகண்ணன்",
    "sathanar": "சாத்தனார்",
    "karikkannanar": "காரிக்கண்ணனார்",
    "vellaikudi": "வெள்ளைக்குடி",
    "vellai": "வெள்ளை",
    "kudi": "குடி",
    "naganar": "நாகனார்",
    "kudapulaviyanar": "குடபுலவியனார்",
    "ilamperuvazhuthi": "இளம்பெருவழுதி",
    "irumpidarthalaiyar": "இரும்பிடர்த்தலையார்",
    "irumbidarthalaiyar": "இரும்பிடர்த்தலையார்",
    "virundhombal": "விருந்தோம்பல்",
    "virundhinarukkum": "விருந்தினருக்கும்",
    "kuzhandhai": "குழந்தை",
    "kuzhandhaiyai": "குழந்தையை",
    "seynandri": "செய்ந்நன்றி",
    "sei": "செய்",
    "nandri": "நன்றி",
    "kondraal": "கொன்றால்",
    "mannippe": "மன்னிப்பே",
    "kalathil": "களத்தில்",
    "por": "போர்",
    "poril": "போரில்",
    "kottai": "கோட்டை",
    "porutkalai": "பொருட்களை",
    "pagirndhu": "பகிர்ந்து",
    "valamudan": "வளமுடன்",
    "valamum": "வளமும்",
    "kollan": "கொல்லன்",
    "eendru": "ஈன்று",
    "purantharuthal": "புறந்தருதல்",
    "kallalai": "கல்லளை",
    "kaaval": "காவல்",
    "marangalai": "மரங்களை",
    "puli": "புலி",
    "thoonaga": "தூணாக",
    "thanni": "தண்ணீர்",
    "ketka": "கேட்க",
    "chiraiyil": "சிறையில்",
    "paaraamal": "பாராமல்",
    "thaniya": "தனியாக",
    "saapidaama": "சாப்பிடாமல்",
    "unnum": "உண்ணும்",
    "unavu": "உணவு",
    "unavin": "உணவின்",
    "unavalikkum": "உணவளிக்கும்",
    "manamuvandhu": "மனமுவந்து",
    "mugam": "முகம்",
    "paarthu": "பார்த்து",
    "arivurai": "அறிவுரை",
    "arivuraitha": "அறிவுரைத்த",
    "thandanai": "தண்டனை",
    "thirundhinaal": "திருந்தினால்",
    "kaattanum": "காட்ட வேண்டும்",
    "vivasaayamum": "விவசாயமும்",
    "aatchiyum": "ஆட்சியும்",
    "mukkiyam": "முக்கியம்",
    "mukkiyathuvam": "முக்கியத்துவம்",
    "arivullavargalukum": "அறிவுள்ளவர்களுக்கும்",
    "edhiri": "எதிரி",
    "naatu": "நாட்டு",
    "naattai": "நாட்டை",
    "koodadhu": "கூடாது",
    "vetta": "வெட்ட",
    "bayandhu": "பயந்து",
    "velipadutha": "வெளிப்படுத்த",
    "thayangum": "தயங்கும்",
    "penn": "பெண்",
    "thaai": "தாய்",
    "thaayin": "தாயின்",
    "vayiru": "வயிறு",
    "maganin": "மகனின்",
    "pirappinaal": "பிறப்பினால்",
    "seyalgalinaal": "செயல்களினால்",
    "padai": "படை",
    "valimai": "வலிமை",
    "nalan": "நலன்",
    "kaakka": "காக்க",
    "vendum": "வேண்டும்",
    "thunai": "துணை",
    "uravaagavum": "உறவாகவும்",
    "balam": "பலம்",
    "selvathai": "செல்வத்தை",
    "koduthu": "கொடுத்து",
    "kodutha": "கொடுத்த",
    "koduthor": "கொடுத்தோர்",
    "uyir": "உயிர்",
    "uyirkoduthore": "உயிர்கொடுத்தோரே",
    "koduthore": "கொடுத்தோரே",
    "vendra": "வென்ற",
    "perunthanmai": "பெருந்தன்மை",
    "thalaivan": "தலைவன்",
    "soozhalum": "சூழலும்",
    "vel": "வேல்",
    "seivadhu": "செய்வது",
    "kadamai": "கடமை",
    "aala": "ஆள",
    "kaappadhu": "காப்பது",
    "pola": "போல",
    "serndhu": "சேர்ந்து",
    "serndhadhu": "சேர்ந்தது",
    "pogiya": "போகிய",
    "indhirar": "இந்திரர்",
    "amudham": "அமிழ்தம்",
    "kidaithaalum": "கிடைத்தாலும்",
    "nilamum": "நிலமும்",
    "kulam": "குளம்",
    "vetti": "வெட்டி",
    "neerai": "நீரை",
    "thekkanum": "தேக்க வேண்டும்",
    "kaveri": "காவிரி",
    "neer": "நீர்",
    "paadugira": "பாடுகிற",
    "gunam": "குணம்",
    "panbu": "பண்பு",
    "mudi": "முடி",
    "manaivi": "மனைவி",
    "arivulla": "அறிவுள்ள",
    "mattumillaamal": "மட்டுமில்லாமல்",
    "mattum": "மட்டும்",
    "dhaan": "தான்",
    "nu": "என்று",
    "la": "இல்",
    "il": "இல்",
}

# Pure English words often mixed into Thanglish queries that should NOT be corrupted
# into broken Tamil phonetic characters (e.g., "full meaning" -> "fஉல் மேநிங்").
ENGLISH_PASSTHROUGH_WORDS: set[str] = {
    "what", "why", "how", "who", "when", "where", "which", "this", "that",
    "the", "and", "or", "in", "on", "at", "by", "for", "with", "from", "about",
    "is", "are", "was", "were", "does", "did", "do", "have", "has", "had",
    "bro", "full", "meaning", "explain", "describe", "tell", "give",
    "poem", "poems", "verse", "verses", "song", "songs", "poet", "king",
    "number", "self", "respect", "friendship", "universal", "brotherhood",
    "chapter", "virtue", "war", "valor", "generosity", "love", "death",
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
    ("nt", "ண்ட்"),
    ("rr", "ற்"),
    ("tt", "ட்ட்"),
    ("kk", "க்க்"),
    ("pp", "ப்ப்"),
    ("cc", "ச்ச்"),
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
    ("f", "ப்"),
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

    _DICT_LOOKUP: dict[str, str] = SANAGAM_DICTIONARY

    def transliterate_word(self, word: str) -> str:
        """
        Transliterate a single Thanglish word into Tamil script.
        First checks Sangam dictionary, passes through clean English words,
        then falls back to syllabic rule engine.
        """
        clean_word = word.lower().strip()
        if not clean_word:
            return word

        # 1. Exact Dictionary Match
        if clean_word in SANAGAM_DICTIONARY:
            return SANAGAM_DICTIONARY[clean_word]

        # 2. Keep clean English helper words uncorrupted in mixed Thanglish queries
        if clean_word in ENGLISH_PASSTHROUGH_WORDS:
            return word

        # 3. Fallback: Syllabic Rule Converter for OOV Words
        return self._syllabic_convert(clean_word)

    def transliterate(self, text: str) -> str:
        """
        Transliterate a full query string from Thanglish to Tamil script.
        Correctly preserves punctuation, whitespace, and non-letter tokens.
        """
        normalized = normalize_text(text)
        if not normalized:
            return text

        tokens = re.findall(r"[a-zA-Z]+|[^a-zA-Z]+", normalized)
        transliterated_tokens = []

        for token in tokens:
            if re.match(r"^[a-zA-Z]+$", token):
                transliterated_tokens.append(self.transliterate_word(token))
            else:
                transliterated_tokens.append(token)

        result = "".join(transliterated_tokens)
        logger.info(f"Thanglish Transliteration: '{text}' -> '{result}'")
        return result

    def _syllabic_convert(self, word: str) -> str:
        """
        Rule-based phonetic syllabic converter for out-of-vocabulary Latin words.
        Handles digraphs, clusters, and word-final Tamil consonant rules.
        """
        # Pre-process colloquial nasal-consonant clusters
        w = word.lower()
        w = w.replace("nja", "ஞ்ச").replace("nje", "ஞ்செ").replace("nji", "ஞ்சி").replace("nju", "ஞ்சு")
        w = w.replace("mba", "ம்ப").replace("mbu", "ம்பு").replace("mbi", "ம்பி")

        i = 0
        result = []
        n = len(w)

        while i < n:
            # If token was already partially transformed to Tamil characters
            if '\u0B80' <= w[i] <= '\u0BFF':
                result.append(w[i])
                i += 1
                continue

            matched = False

            # If at start of word, check independent vowels (e.g. 'a' -> 'அ', 'oo' -> 'ஊ')
            if i == 0:
                for v_lat, v_tam in INDEPENDENT_VOWELS:
                    if w.startswith(v_lat, i):
                        result.append(v_tam)
                        i += len(v_lat)
                        matched = True
                        break
                if matched:
                    continue

            # Word-final consonant special cases in Tamil (e.g. -n -> ன், -l -> ல், -r -> ர், -m -> ம்)
            if i == n - 1:
                if w[i] == "n":
                    result.append("ன்")
                    i += 1
                    continue
                elif w[i] == "l":
                    result.append("ல்")
                    i += 1
                    continue
                elif w[i] == "r":
                    result.append("ர்")
                    i += 1
                    continue
                elif w[i] == "m":
                    result.append("ம்")
                    i += 1
                    continue

            # Check combined Syllabic (Consonant + Vowel) table
            for combo_lat, combo_tam in SYLLABIC_TABLE:
                if w.startswith(combo_lat, i):
                    result.append(combo_tam)
                    i += len(combo_lat)
                    matched = True
                    break

            if matched:
                continue

            # Check Pure Consonants
            for c_lat, c_tam in CONSONANTS:
                if w.startswith(c_lat, i):
                    result.append(c_tam)
                    i += len(c_lat)
                    matched = True
                    break

            if matched:
                continue

            # Check Single Independent Vowels in middle
            for v_lat, v_tam in INDEPENDENT_VOWELS:
                if w.startswith(v_lat, i):
                    result.append(v_tam)
                    i += len(v_lat)
                    matched = True
                    break

            if not matched:
                result.append(w[i])
                i += 1

        return "".join(result)
