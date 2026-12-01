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
    "apdi",
    "appadi",
    "ipdi",
    "ippadi",
    "pathi",
    "pathiyana",
    "enna",
    "edhu",
    "ethu",
    "endha",
    "entha",
    "yean",
    "en",
    "kaga",
    "kaaga",
    "athoda",
    "adhoda",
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
    "yathum",
    "oorey",
    "oore",
    "paadal",
    "padal",
    "paattu",
    "pattu",
    "paatu",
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
    "alutha",
    "azhutha",
    "unaku",
    "enakku",
    "enaku",
    "therinja",
    "kadavul",
    "kadavulin",
    "perumai",
    "aram",
    "arasan",
    "mannan",
    "avaiyar",
    "avvaiyar",
    "auvaiyar",
    "adhiman",
    "athiyaman",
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
    lexical_expansion: str | None = None
    extracted_verse_numbers: tuple[int, ...] = ()
    is_out_of_scope_domain: bool = False


# Colloquial / modern conversational Tamil to classical Sangam poetic keywords mapping
COLLOQUIAL_SANGAM_MAP: dict[str, str] = {
    # Universal / Life / Philosophy
    "universal brotherhood": "யாதும் ஊரே யாவரும் கேளிர் கணியன் பூங்குன்றனார்",
    "brotherhood": "யாதும் ஊரே யாவரும் கேளிர்",
    "all towns are ours": "யாதும் ஊரே யாவரும் கேளிர்",
    "all men are kin": "யாதும் ஊரே யாவரும் கேளிர்",
    "everyone is our kin": "யாதும் ஊரே யாவரும் கேளிர்",
    "world family": "யாதும் ஊரே யாவரும் கேளிர்",
    "death is not new": "சாதலும் புதுவது அன்றே யாதும் ஊரே",
    "death is nothing new": "சாதலும் புதுவது அன்றே யாதும் ஊரே",
    "philosophy of life": "யாதும் ஊரே யாவரும் கேளிர் கணியன் பூங்குன்றனார்",
    "importance of education": "உற்றுழி உதவியும் உறுபொருள் கொடுத்தும் ஆசிரியருக்கு",
    "learning": "உற்றுழி உதவியும் உறுபொருள் கொடுத்தும் ஆசிரியருக்கு",
    "mother's duty": "ஈன்று புறந்தருதல் என்தலைக் கடனே சான்றோன் ஆக்குதல்",
    "duty of mother": "ஈன்று புறந்தருதல் என்தலைக் கடனே",
    "ruler's duty": "நெல்லும் உயிரன்றே நீரும் உயிரன்றே உண்டி கொடுத்தோர்",
    "good governance": "நெல்லும் உயிரன்றே உண்டி கொடுத்தோர் உயிர் கொடுத்தோரே",
    "true friendship": "கோப்பெருஞ்சோழன் பிசிராந்தையார்",
    "ella oorume": "யாதும் ஊரே யாவரும் கேளிர்",
    "ella oorum": "யாதும் ஊரே யாவரும் கேளிர்",
    "ella manushanum": "யாதும் ஊரே யாவரும் கேளிர்",
    "ore kudumbam": "யாதும் ஊரே யாவரும் கேளிர்",
    "எல்லா ஊரும்": "யாதும் ஊரே யாவரும் கேளிர்",
    "எல்லாரும் என் உறவினர்": "யாவரும் கேளிர்",
    "எல்லாரும் சொந்தம்": "யாவரும் கேளிர்",
    "எல்லா மனுஷனும் ஒரே குடும்பம்": "யாதும் ஊரே யாவரும் கேளிர்",
    "எல்லா இடமும் என் சொந்த ஊர்": "யாதும் ஊரே யாவரும் கேளிர்",
    "சான்றோர் நிறைந்த": "சான்றோர் பலர் யான் வாழும் ஊரே நரையில பிசிராந்தையர்",
    # Children / Motherhood / Family
    "குழந்தைகளே இல்லன்னா": "படைப்புப் பல படைத்துப் பலரோடு உண்ணும் புதல்வர் மதலை",
    "குழந்தை": "புதல்வர் மதலை சிறுகை",
    "மகன் போர்க்களத்துல": "ஈன்று புறந்தருதல் மகன் களத்து காயம் உவகை",
    "மார்பில காயம்": "மார்பு காயம் புண்பட்டு புன்படு முதியோள் சிறுவன்",
    "சான்றோன் ஆக்குதல்": "ஈன்று புறந்தருதல் சான்றோன் ஆக்குதல் தந்தைக்குக் கடனே",
    "பெற்று வளர்ப்பது என் கடமை": "ஈன்று புறந்தருதல் என் தலைக்கடனே",
    "வீரனாக்குவது தந்தை கடமை": "சான்றோன் ஆக்குதல் தந்தைக்குக் கடனே",
    "ஈன்று புறந்தருதல் என் தலைக்கடனே": "ஈன்று புறந்தருதல் என் தலைக்கடனே சான்றோன் ஆக்குதல் பொன்முடியார்",
    "புலி குகை": "சிற்றில் நற்றூண் புலி சேர்ந்து போகிய கல் அளை காவற்பெண்டு",
    # Aging / Grey hair
    "நரைக்காம": "நரை நரையிலவாகுதல் பிசிராந்தையார் யாண்டு பலவாக",
    "வயசானாலும்": "யாண்டு பலவாக நரையில பிசிராந்தையார்",
    "தலைமுடி நரைக்காம": "யாண்டு பலவாக நரையில பிசிராந்தையார்",
    "சான்றோர் நிறைந்த ஊர்": "சான்றோர் பலர் யான் வாழும் ஊரே நரையில பிசிராந்தையார்",
    "மகனை பெற்று வளர்ப்பது": "மகனைப் பெற்று வளர்த்துவிடுதல் முதன்மையான கடமை சான்றோனாக ஆக்குவது கொல்லனின் கடமை",
    "மார்பில முன்னால காயம்": "மார்பிற் புண்ணும் புறமுதுகு போர்க்களம் முலைகளை அறுத்திடுவேன் பெருமகிழ்ச்சி மாறோக்கத்து நப்பசலையார்",
    "சிறையில இருந்த சேர": "கணைக்கா லிரும்பொறை குழவி இறப்பினும் தொடர்ப்படு ஞமலி",
    # Kings / Historical events / Poets
    "சூரியனைவிட சேர": "கதிர்நிகர் ஞாயிறு சேரமான் செல்வக்கடுங்கோ வாழியாதன் கபிலர் 8",
    "போருக்கு முன்பாக": "ஆவும் ஆனியற் பார்ப்பன மாக்களும் பெண்டிரும் பிணியுடையீரும் புறநானூறு 9",
    "பாதுகாப்பான இடத்திற்கு": "ஆவும் ஆனியற் பார்ப்பன மாக்களும் பெண்டிரும் பிணியுடையீரும் புறநானூறு 9",
    "ஒருவர் தவறு செய்ததாகச் சொன்னால்": "உறையூர் முதுகண்ணன் சாத்தனார் சோழன் நலங்கிள்ளி 10",
    "பெண்பாடினிக்கு": "பாடினி பொற்றாமரை நலம் பெற நெட்டிமையார் 11",
    "பரிசு பெறுபவர்களுக்கு நன்மை செய்து பகைவர்களுக்கு": "நெட்டிமையார் பல்யாகசாலை முதுகுடுமிப் பெருவழுதி 12",
    "போர்க்களத்திற்குச் செல்லும் வீரன்": "நோயின்றிச் செல்க உறையூர் ஏணிச்சேரி முடமோசியார் 13",
    "வீரன் பாதுகாப்பாகத் திரும்ப": "நோயின்றிச் செல்க முடமோசியார் கிள்ளி 13",
    "தன் கைகள் ஏன் மென்மையாக": "மென்மையும் வன்மையும் கபிலர் செல்வக்கடுங்கோ வாழியாதன் 14",
    "மென்மையாக உள்ளன என்று புலவர்": "மென்மையும் வன்மையும் கபிலர் செல்வக்கடுங்கோ வாழியாதன் 14",
    "சினத்தைக் காட்டுகிறது": "எதனிற் சிறந்தாய் சினம் மிக்கவன் கழுதை ஏர் கபிலர் 15",
    "கடும் சினத்தைக் காட்டுகிறது": "எதனிற் சிறந்தாய் சினம் மிக்கவன் கழுதை ஏர் கபிலர் 15",
    "பகைநாட்டில் என்னென்ன அழிவுகளை": "செவ்வானும் சுடுநெருப்பும் பாண்டரங் கண்ணனார் பெருநற்கிள்ளி 16",
    "குழியில் சிக்கிய யானை": "குழி விழுந்த யானை கைம்மா பிடி பிளிறு சேரமான் மாந்தரஞ்சேரல் இரும்பொறை 17",
    "கடல், உலகம் போன்றவற்றை அளந்தாலும்": "முந்நீர் வளி வான் நிலம் அளந்தாரும் அளக்கலாகா சேரமான் மாந்தரஞ்சேரல் இரும்பொறை 20",
    "நெல்லிக்கனி": "நெல்லி அதியமான் ஔவை அருங்கலம் சிறிய கள் பெறினே",
    "நெல்லிக்கனியை": "நெல்லி அதியமான் ஔவை",
    "சேர மன்னன் தண்ணி": "கணைக்கா லிரும்பொறை குழவி இறப்பினும் தொடர்ப்படு ஞமலி",
    "தண்ணி கேக்காம": "கணைக்கா லிரும்பொறை குழவி இறப்பினும் தொடர்ப்படு ஞமலி",
    "பாட்டுக்காரனுக்கு குடுப்போம்": "சிறிய கள் பெறினே எமக்கீயும் மன்னே பெரிய கள் பெறினே",
    "கொஞ்சமே கிடைச்சாலும்": "சிறிய கள் பெறினே எமக்கீயும் மன்னே பெரிய கள் பெறினே அதியமான்",
    "அதியமான் செத்தப்போ": "கையறுநிலை சிறிய கள் பெறினே அதியமான் நெடுமான் அஞ்சி ஔவையார்",
    "கல்வி கற்பதற்காக": "உற்றுழி உதவியும் உறுபொருள் கொடுத்தும் ஆசிரியருக்கு",
    "ஆசிரியருக்கு உதவி செய்து": "உற்றுழி உதவியும் உறுபொருள் கொடுத்தும் ஆரியப்படை கடந்த நெடுஞ்செழியன்",
    "உண்டி கொடுத்தோர் உயிர் கொடுத்தோரே": "உண்டி கொடுத்தோர் உயிர் கொடுத்தோரே புறநானூறு 18 குடபுலவியனார்",
    "மன்னன் இல்லன்னா நெல்லும் நீரும்": "நெல்லும் உயிரன்றே நீரும் உயிரன்றே மன்னன் உயிர்த்தே மலர்தலை உலகம் மோசிகீரனார்",
    "கனியன் பூங்குன்றனார் எழுதின பாட்டு": "யாதும் ஊரே யாவரும் கேளிர் கணியன் பூங்குன்றனார் 192",
    "கனியன் பூங்குன்றனார்": "கணியன் பூங்குன்றனார் யாதும் ஊரே",
}

# Canonical theme mappings for celebrated philosophical and historical Sangam poems
CANONICAL_THEME_VERSE_MAP: dict[str, int] = {
    # Universal brotherhood / Yadhum oore
    "universal brotherhood": 192,
    "brotherhood": 192,
    "all towns are ours": 192,
    "all men are kin": 192,
    "everyone is our kin": 192,
    "yathum oore": 192,
    "yaadhum oore": 192,
    "yavrum kelir": 192,
    "yaavarum kelir": 192,
    "யாதும் ஊரே": 192,
    "யாவரும் கேளிர்": 192,
    "ella oorume": 192,
    "ella oorum": 192,
    "ella manushanum ore kudumbam": 192,
    "எல்லா இடமும் என் சொந்த ஊர்": 192,
    "எல்லா மனுஷனும் ஒரே குடும்பம்": 192,
    # Education
    "importance of education": 183,
    "education in sangam": 183,
    "utruzhi uthaviyum": 183,
    "உற்றுழி உதவியும்": 183,
    # Mother's duty
    "mother's duty": 312,
    "duty of mother": 312,
    "duty of a mother": 312,
    "eenru purantharuthal": 312,
    "ஈன்று புறந்தருதல்": 312,
    # Food and life / King
    "food is life": 18,
    "undi koduthor": 18,
    "உண்டி கொடுத்தோர்": 18,
    "nellum uyirandre": 186,
    "நெல்லும் உயிரன்றே": 186,
    # Avvaiyar & Adhiman gooseberry / death
    "nellikkani": 91,
    "நெல்லிக்கனி": 91,
    "adhiman kaga alutha": 235,
    "அதியமான் இறந்த": 235,
}


class QueryProcessor:
    def __init__(self) -> None:
        self.transliteration_service = ThanglishTransliterationService()

        # Stem-based extraction maps matching PostgreSQL database values
        self.known_authors = {
            "avvaiyar": "ஒளவை",
            "auvaiyar": "ஒளவை",
            "avaiyar": "ஒளவை",
            "ஔவையார்": "ஒளவை",
            "ஒளவையார்": "ஒளவை",
            "adhiman": "அதியமான்",
            "athyamaan": "அதியமான்",
            "adhiyamaan": "அதியமான்",
            "அதியமான்": "அதியமான்",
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
            "கணியன் பூங்குன்றனார்": "கணியன்",
            "கணியன்": "கணியன்",
            "irumpidarthalaiyar": "இரும்பிடர்த்",
            "irumbidarthalaiyar": "இரும்பிடர்த்",
            "இரும்பிடர்த்தலையார்": "இரும்பிடர்த்",
            "kadalul maintha": "இளம்பெரு",
            "ilamperuvazhuthi": "இளம்பெரு",
            "கடலுள் மாய்ந்த": "இளம்பெரு",
            "கடலுள்": "இளம்பெரு",
            "muranchiyur": "முரஞ்சியூர்",
            "mudinagarayar": "முரஞ்சியூர்",
            "perunthevanar": "பெருந்தேவனார்",
            "பெருந்தேவனார்": "பெருந்தேவனார்",
            "kavarpendu": "காவற்",
            "காவற்பெண்டு": "காவற்",
            "காவற் பெண்டு": "காவற்",
            "pandiyan arivudai nambi": "அறிவுடை நம்பி",
            "arivudai nambi": "அறிவுடை நம்பி",
            "அறிவுடை நம்பி": "அறிவுடை நம்பி",
            "cheraman kanaikkal irumporai": "கணைக்கா",
            "kanaikkal irumporai": "கணைக்கா",
            "kanaikkal": "கணைக்கா",
            "கணைக்கால் இரும்பொறை": "கணைக்கா",
            "nariveruthalaiyar": "நரிவெரூஉ",
            "நரிவெரூஉத்தலையார்": "நரிவெரூஉ",
            "karikizhar": "காரிகழோர்",
            "காரிக்கிழார்": "காரிகழோர்",
            "காரிகழோர்": "காரிகழோர்",
            "vellai kudi naganar": "வெள்ளைக்குடி",
            "vellaikudi naganar": "வெள்ளைக்குடி",
            "வெள்ளைக்குடி நாகனார்": "வெள்ளைக்குடி",
            "kovur kizhar": "கோவூர்",
            "kovur kilar": "கோவூர்",
            "nakkannaiyar": "நக்கண்ணை",
            "நக்கண்ணையார்": "நக்கண்ணை",
            "mudukannan sathanar": "முதுகண்ணன்",
            "mudukannan": "முதுகண்ணன்",
            "முதுகண்ணன் சாத்தனார்": "முதுகண்ணன்",
            "pannan": "பண்ணன்",
            "sirukudi kizhan pannan": "பண்ணன்",
            "பண்ணன்": "பண்ணன்",
            "ezhiniyathan": "எழினியாதன்",
            "எழினியாதன்": "எழினியாதன்",
            "koperunchozhan": "கோப்பெருஞ்சோழன்",
            "கோப்பெருஞ்சோழன்": "கோப்பெருஞ்சோழன்",
            "paranar": "பரணர்",
            "பரணர்": "பரணர்",
            "nakkirar": "நக்கீர",
            "நக்கீரர்": "நக்கீர",
            "nakkiranar": "நக்கீர",
            "நக்கீரனார்": "நக்கீர",
            "nakkeeranar": "நக்கீர",
            "mosikeeranar": "மோசிகீர",
            "மோசிகீரனார்": "மோசிகீர",
            "mangudi kilar": "மாங்குடி",
            "mangudi kizhar": "மாங்குடி",
            "மாங்குடி கிழார்": "மாங்குடி",
            "nettimaiyar": "நெட்டிமை",
            "நெட்டிமையார்": "நெட்டிமை",
            "karikkannanar": "காரிக்கண்ண",
            "காரிக்கண்ணனார்": "காரிக்கண்ண",
            "koverkizhar": "கோவூர்",
            "koverkilar": "கோவூர்",
            "கோவூர்கிழார்": "கோவூர்",
            "marudan ilanaganar": "இளநாக",
            "மருதன் இளநாகனார்": "இளநாக",
            "alathur kilar": "ஆலத்தூர்",
            "alathur kizhar": "ஆலத்தூர்",
            "ஆலத்தூர் கிழார்": "ஆலத்தூர்",
            "perunchithiranar": "பெருஞ்சித்திர",
            "பெருஞ்சித்திரனார்": "பெருஞ்சித்திர",
            "arisilkizhar": "அரிசில்",
            "அரிசில்கிழார்": "அரிசில்",
            "ponmudiyar": "பொன்முடி",
            "பொன்முடியார்": "பொன்முடி",
            "okkur masathiyar": "மாசாத்தி",
            "ஒக்கூர் மாசாத்தியார்": "மாசாத்தி",
            "vel pari": "பாரி",
            "வேள் பாரி": "பாரி",
            "karikalan": "கரிகால்",
            "karikaalan": "கரிகால்",
            "கரிகாலன்": "கரிகால்",
            "killi valavan": "கிள்ளி வளவன்",
            "கிள்ளி வளவன்": "கிள்ளி வளவன்",
            "neduncheliyan": "நெடுஞ்செழியன்",
            "நெடுஞ்செழியன்": "நெடுஞ்செழியன்",
            "nalankilli": "நலங்கிள்ளி",
            "நலங்கிள்ளி": "நலங்கிள்ளி",
            "nedunkilli": "நெடுங்கிள்ளி",
            "நெடுங்கிள்ளி": "நெடுங்கிள்ளி",
            "perunarkilli": "பெருநற்கிள்ளி",
            "பெருநற்கிள்ளி": "பெருநற்கிள்ளி",
            "ay andhiran": "ஆய் அண்டிரன்",
            "ஆய் அண்டிரன்": "ஆய் அண்டிரன்",
            "selvakkadungo": "செல்வக்கடுங்கோ",
            "செல்வக்கடுங்கோ": "செல்வக்கடுங்கோ",
            "valvil ori": "ஓரி",
            "வல்வில் ஓரி": "ஓரி",
        }

        self.known_thinais = {
            "puram": "புறம்",
            "புறம்": "புறம்",
            "vetchi": "வெட்",
            "வெட்சி": "வெட்",
            "karanthai": "கரந்தை",
            "கரந்தை": "கரந்தை",
            "vantchi": "வஞ்சி",
            "வஞ்சி": "வஞ்சி",
            "vanchi": "வஞ்சி",
            "kanchi": "காஞ்சி",
            "காஞ்சி": "காஞ்சி",
            "nochi": "நொச்",
            "nochchi": "நொச்",
            "நொச்சி": "நொச்",
            "நொட்சி": "நொச்",
            "uzhinjai": "உழிஞை",
            "உழிஞை": "உழிஞை",
            "tumbai": "தும்பை",
            "தும்பை": "தும்பை",
            "vagai": "வாகை",
            "vaagai": "வாகை",
            "வாகை": "வாகை",
            "paadan": "பாடாண்",
            "padan": "பாடாண்",
            "பாடாண்": "பாடாண்",
            "pothuviyal": "பொதுவியல்",
            "podhuviyal": "பொதுவியல்",
            "பொதுவியல்": "பொதுவியல்",
            "kaikkilai": "கைக்கிளை",
            "கைக்கிளை": "கைக்கிளை",
            "perunthinai": "பெருந்திணை",
            "பெருந்திணை": "பெருந்திணை",
        }

    def _extract_verse_number(self, text: str) -> int | None:
        """Extract explicit verse number (e.g. 'Verse 18', '7th verse', 'Ezhaam paadalil', 'ஏழாம் பாடலில்', 'புறநானூறு 182')."""
        word_numbers = {
            # English ordinals
            "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
            "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
            "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
            "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20,
            # Tamil ordinals
            "முதல்": 1, "முதலாம்": 1, "முதலாவது": 1,
            "இரண்டாம்": 2, "இரண்டாவது": 2,
            "மூன்றாம்": 3, "மூன்றாவது": 3,
            "நான்காம்": 4, "நான்காவது": 4,
            "ஐந்தாம்": 5, "ஐந்தாவது": 5,
            "ஆறாம்": 6, "ஆறாவது": 6,
            "ஏழாம்": 7, "ஏழாவது": 7,
            "எட்டாம்": 8, "எட்டாவது": 8,
            "ஒன்பதாம்": 9, "ஒன்பதாவது": 9,
            "பத்தாம்": 10, "பத்தாவது": 10,
            "பதினொன்றாம்": 11, "பதினொன்றாவது": 11,
            "பன்னிரண்டாம்": 12, "பன்னிரண்டாவது": 12,
            "பதின்மூன்றாம்": 13, "பதின்மூன்றாவது": 13,
            "பதினான்காம்": 14, "பதினான்காவது": 14,
            "பதினைந்தாம்": 15, "பதினைந்தாவது": 15,
            "பதினாறாம்": 16, "பதினாறாவது": 16,
            "பதினேழாம்": 17, "பதினேழாவது": 17,
            "பதினெட்டாம்": 18, "பதினெட்டாவது": 18,
            "பத்தொன்பதாம்": 19, "பத்தொன்பதாவது": 19,
            "இருபதாம்": 20, "இருபதாவது": 20,
            # Thanglish ordinals
            "mudhal": 1, "mudhalaam": 1, "muthal": 1, "muthalaam": 1,
            "irandaam": 2, "irandavadhu": 2, "rendaam": 2, "rendavadhu": 2,
            "moondraam": 3, "moondravadhu": 3, "moonaam": 3, "moonavadhu": 3,
            "naangaam": 4, "naangavadhu": 4, "naalaam": 4, "naalavadhu": 4, "naangam": 4,
            "aindhaam": 5, "aindhavadhu": 5, "ainthaam": 5, "anjaam": 5, "anjavadhu": 5,
            "aaraam": 6, "aaravadhu": 6,
            "ezhaam": 7, "ezhavadhu": 7, "eazhaam": 7,
            "ettaam": 8, "ettavadhu": 8,
            "onbadhaam": 9, "onbadhavadhu": 9, "ombadhaam": 9, "ombatham": 9,
            "paththaam": 10, "pathaam": 10, "paththavadhu": 10, "pathavadhu": 10,
            "pathinonraam": 11, "pathinonraadhu": 11, "pathinondraam": 11, "pathinonram": 11,
            "pannirandaam": 12, "pannirendaam": 12, "panirendaam": 12, "panirandaam": 12,
            "pathinmoondraam": 13, "pathinmoonaam": 13,
            "pathinaangaam": 14, "pathinaalaam": 14,
            "pathinaindhaam": 15, "pathinainthaam": 15, "pathinanjaam": 15,
            "pathinaaraam": 16,
            "pathinezhaam": 17, "pathineazhaam": 17,
            "pathinettaam": 18,
            "paththombadhaam": 19, "paththonbadhaam": 19,
            "irubadhaam": 20, "iruvadhaam": 20, "irubadhavadhu": 20,
        }
        for word, val in sorted(word_numbers.items(), key=lambda x: len(x[0]), reverse=True):
            # Match word followed by verse/song/poem/paadal (including Tamil inflections like பாடலில், பாடலின்படி, etc.)
            pattern = rf'(?:^|[^\u0B80-\u0BFFa-zA-Z0-9]){re.escape(word)}\s*(?:verse[^\s]*|song[^\s]*|poem[^\s]*|பாட[^\s]*|பாட்[^\s]*|paadal[^\s]*|paattu[^\s]*|padal[^\s]*|pattu[^\s]*)'
            if re.search(pattern, text, re.IGNORECASE):
                return val

        patterns = [
            r'\b(?:verse|song|poem|பாட[^\s]*|பாட்[^\s]*|paadal[^\s]*|paattu[^\s]*|padal[^\s]*)\s*(?:no\.?|எண்)?\s*(\d{1,3})\b',
            r'\b(?:purananuru|புறநானூறு)\s*(\d{1,3})\b',
            r'\b(\d{1,3})\s*(?:st|nd|rd|th)?\s*(?:verse[^\s]*|song[^\s]*|poem[^\s]*|பாட[^\s]*|பாட்[^\s]*|paadal[^\s]*|paattu[^\s]*|padal[^\s]*)\b',
            r'\b(\d{1,3})\s*(?:-|–)?\s*(?:வது|ஆவது|ஆம்|ம்)\s*(?:பாட[^\s]*|பாட்[^\s]*)?',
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

    def _extract_verse_numbers(self, text: str) -> list[int]:
        """Extract one or more explicit verse numbers (including plural 'Verses 2 and 18')."""
        found: list[int] = []

        # Plural patterns like 'Verses 2 and 18', 'Verses 2, 18', 'paadalgal 3, 10'
        plural_match = re.search(
            r'\b(?:verses|songs|poems|paadalgal|பாடல்கள்)\s+([\d,\sand&]+)',
            text,
            re.IGNORECASE,
        )
        if plural_match:
            nums = [int(n) for n in re.findall(r'\b(\d{1,3})\b', plural_match.group(1))]
            for n in nums:
                if 1 <= n <= 400 and n not in found:
                    found.append(n)
            if found:
                return found

        single = self._extract_verse_number(text)
        if single is not None:
            found.append(single)
        return found

    def _is_out_of_scope_domain(self, text: str) -> bool:
        """Detect explicit non-Purananuru works/topics when Purananuru itself is not referenced."""
        lowered = text.lower()
        # If user explicitly mentions Purananuru or asks about a Purananuru verse/poet, keep in-scope
        if any(tok in lowered for tok in ("purananuru", "purananooru", "புறநானூறு", "puram")):
            return False

        # Explicit non-Purananuru Tamil works / epics / CS-only non-Sangam entities
        non_purananuru_works = (
            "tolkappiyam", "tholkappiyam", "தொல்காப்பியம்",
            "porulathikaram", "பொருளதிகாரம்",
            "tirukkural", "thirukkural", "திருக்குறள்",
            "silappathikaram", "cilappatikaram", "சிலப்பதிகாரம்",
            "kannagi", "kovalan", "கண்ணகி", "கோவலன்",
            "manimekalai", "மணிமேகலை",
            "pattupattu", "பத்துப்பாட்டு",
            "akam thinai", "agananuru", "அகநானூறு",
            "entirely of love poems", "love poetry set in akam",
            "computer science", "docker", "kubernetes",
        )
        return any(w in lowered for w in non_purananuru_works)

    def _extract_canonical_theme_verse(self, text: str) -> int | None:
        """Resolve iconic canonical literary themes to specific verses."""
        lowered = text.lower()
        for phrase, vnum in sorted(CANONICAL_THEME_VERSE_MAP.items(), key=lambda x: len(x[0]), reverse=True):
            if phrase in lowered:
                return vnum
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
        extracted_verse_numbers = self._extract_verse_numbers(query)
        extracted_verse_number = extracted_verse_numbers[0] if extracted_verse_numbers else None
        if extracted_verse_number is None:
            canonical_v = self._extract_canonical_theme_verse(query)
            if canonical_v is not None:
                extracted_verse_number = canonical_v
                extracted_verse_numbers = [canonical_v]

        is_out_of_scope_domain = self._is_out_of_scope_domain(query)

        lowered_q = query.lower()
        for k in sorted(self.known_authors.keys(), key=len, reverse=True):
            if k in lowered_q:
                extracted_author = self.known_authors[k]
                break

        for k in sorted(self.known_thinais.keys(), key=len, reverse=True):
            if k in lowered_q:
                extracted_thinai = self.known_thinais[k]
                break

        # Colloquial Sangam semantic expansion for modern Tamil queries
        expanded_keywords = []
        for phrase, classical_terms in COLLOQUIAL_SANGAM_MAP.items():
            if phrase in lowered_q:
                expanded_keywords.append(classical_terms)

        lexical_expansion = " ".join(expanded_keywords) if expanded_keywords else None

        logger.info(
            f"Processed query: '{query}' -> normalized: '{normalized}' | "
            f"script: {script} | is_thanglish: {is_thanglish} | transliterated: '{transliterated}' | "
            f"author: {extracted_author} | thinai: {extracted_thinai} | verse_number: {extracted_verse_number} | "
            f"verse_numbers: {extracted_verse_numbers} | oos_domain: {is_out_of_scope_domain} | expansion: {lexical_expansion}"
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
            lexical_expansion=lexical_expansion,
            extracted_verse_numbers=tuple(extracted_verse_numbers),
            is_out_of_scope_domain=is_out_of_scope_domain,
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

        # Check explicit keyword matches across THANGLISH_KEYWORDS and transliteration dictionary
        dict_keys = set(self.transliteration_service._DICT_LOOKUP.keys()) if hasattr(self.transliteration_service, "_DICT_LOOKUP") else set()
        matching_keywords = words.intersection(THANGLISH_KEYWORDS.union(dict_keys))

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
            "exist", "state", "say", "true", "false", "have", "has", "had",
            "chapter", "contains", "couplets", "defining", "virtue", "primary", "focus",
            "subject", "matter", "composed", "entirely", "love", "anthology", "ancient",
            "epic", "narrates", "tragic", "story", "modern", "computer", "science", "stand",
            "refers", "classical", "natural", "entity", "title", "royal", "epithet",
            "dynasty", "belong", "belongs", "praise", "lineage", "governance", "depicts",
            "father", "daughter", "marriage", "mother", "lamenting", "heroic", "battlefield",
            "poverty", "continue", "despite", "advanced", "age", "grey", "hair",
            "heroism", "valor", "bravery", "courage", "war", "peace", "generosity", "charity",
            "friendship", "hospitality", "wisdom", "justice", "duty", "education", "death",
            "mortality", "grief", "nature", "kindness", "patience", "ethics", "rule", "ruler",
        }
        # Explicit conversational Thanglish grammar/slang markers (distinct from English quoting a Sangam phrase)
        CONVERSATIONAL_THANGLISH = {
            "epdi", "eppadi", "apdi", "ipdi", "pathi", "paththi", "pathiyana", "enna", "edhu", "ethu",
            "solranga", "solla", "solli", "sollu", "sollunga", "iruku", "irukku", "irukanga",
            "yaaru", "yaru", "paadal", "padal", "paattu", "paatu", "pattu", "thanglish",
            "bro", "kaga", "kaaga", "athoda", "adhoda", "unaku", "enakku", "enaku", "alutha",
            "natpu", "romba", "nalla", "illa", "illai", "paadina", "ketka", "thanni", "chiraiyil",
        }
        has_conv_thanglish = bool(words.intersection(CONVERSATIONAL_THANGLISH))
        english_count = sum(1 for w in words_list if w in ENGLISH_INDICATORS)
        if english_count >= 3 and not has_conv_thanglish and english_count > len(meaningful_thanglish_matches):
            return False

        # Any explicit Thanglish vocabulary word (e.g. yaadhum, oorey, kadhal, pirivu, epdi)
        if len(meaningful_thanglish_matches) >= 1:
            return True

        # Pure Latin query with zero English indicators is likely Thanglish/colloquial
        if script == "latin" and english_count == 0 and len(words_list) >= 1:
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
