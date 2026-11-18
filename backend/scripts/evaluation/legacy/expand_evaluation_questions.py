"""
====================================================================================================
PURANANURU RAG - EVALUATION BENCHMARK SUITE EXPANDER
====================================================================================================

PURPOSE:
    Expands data/evaluation_questions.json from 26 to 50 comprehensive evaluation questions across
    6 query categories (English Conceptual, Tamil Exact, Thanglish Transliterated, Terminology,
    Thinai/Thurai, Out-of-Scope) to thoroughly benchmark RAG retrieval precision.

EXECUTION ROLE:
    [Setup & Ingestion Batch Script] - Benchmarking setup generator.
====================================================================================================
"""

import json
import sys
from pathlib import Path

_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent
ROOT_DIR = PROJECT_ROOT
EVAL_PATH = ROOT_DIR / "data" / "evaluation_questions.json"


def expand_questions() -> None:
    questions = [
        # --- English Conceptual ---
        {
            "question_id": "Q01",
            "category": "English Conceptual",
            "question": "According to Kudapulaviyanar in Verse 18, what is the relationship between food, water, land, and life?",
            "options": [
                "A) Food is secondary to spiritual enlightenment, and land belongs strictly to the gods.",
                "B) Water is a threat to the land, and those who distribute food are commercial traders.",
                "C) Land and water must be combined to produce food; therefore, those who give food are the true creators of life and body.",
                "D) Human life is independent of food, and water should only be stored for domestic cleansing."
            ],
            "correct_answer": "C",
            "source_verses": [18],
            "explanation": "Verse 18 notes: 'நீரும் நிலமும் புணரியோர் ஈண்டு உடம்பும் உயிரும் படைத்திசினோரே' (Those who combined land and water created body and life)."
        },
        {
            "question_id": "Q02",
            "category": "English Conceptual",
            "question": "In Verse 182 ('Undal Amma Ivvulagam'), why does the world continue to exist according to Kadalul Maintha Ilamperuvazhuthi?",
            "options": [
                "A) Because of divine protection of celestial deities.",
                "B) Because of noble people who do not eat sweet nectar alone and live unselfishly for others.",
                "C) Because of abundant physical wealth and military strength.",
                "D) Because the world is eternal and unaffected by virtue."
            ],
            "correct_answer": "B",
            "source_verses": [182],
            "explanation": "Verse 182 celebrates noble individuals who do not consume nectar alone ('இந்திரர் அமிழ்தம்') and live unselfishly."
        },
        {
            "question_id": "Q03",
            "category": "English Conceptual",
            "question": "In Verse 191, what reason does the poet Pisiranthaiyar give for having no grey hair despite his advanced age?",
            "options": [
                "A) He uses a secret herbal dye.",
                "B) He performs daily ascetic rituals.",
                "C) He resides in a cool mountain climate.",
                "D) His wife is virtuous, his children are wise, his servants are loyal, and his king is noble."
            ],
            "correct_answer": "D",
            "source_verses": [191],
            "explanation": "Verse 191 lists virtuous family, loyal servants, and a noble king as reasons for youthful longevity."
        },
        {
            "question_id": "Q04",
            "category": "English Conceptual",
            "question": "What is the core philosophical concept of Kaniyan Poongundranar's Verse 192 ('Yadhum Oore Yavarum Kelir')?",
            "options": [
                "A) Good and evil are sent directly by gods.",
                "B) Suffering is caused by ancestors.",
                "C) Good and evil do not come from others; pain and its relief are self-caused.",
                "D) The wealthy are destined for joy, poor for suffering."
            ],
            "correct_answer": "C",
            "source_verses": [192],
            "explanation": "Verse 192 teaches 'தீதும் நன்றும் பிறர்தர வாரா' (good and evil do not come from others)."
        },
        {
            "question_id": "Q05",
            "category": "English Conceptual",
            "question": "In Verse 3, what advice does Irumpidarthalaiyar give to the Pandiyan king regarding poverty?",
            "options": [
                "A) Ignore the poor to focus on military.",
                "B) Relieve the suffering of the poor to earn lasting glory.",
                "C) Impose heavy taxes.",
                "D) Banish beggars from capital."
            ],
            "correct_answer": "B",
            "source_verses": [3],
            "explanation": "Praising king's duty to protect citizens and relieve poverty."
        },

        # --- Tamil Exact Phrase Matches ---
        {
            "question_id": "Q06",
            "category": "Tamil Exact",
            "question": "இந்திரர் அமிழ்தம் இயைவது ஆயினும் இனிது எனத் தமியர் உண்டலும் இலரே (புறநானூறு 182) - இப்பாடல் வரியின் பொருள் என்ன?",
            "options": ["A) அமிர்தம் கிடைத்தால் தனியாக உண்ண வேண்டும்.", "B) அமிர்தமே கிடைப்பினும் பிறருக்குக் கொடுக்காமல் தனியாக உண்ணாத நற்குணம்.", "C) இந்திரன் சோழ மன்னனுக்கு அமிர்தம் அளித்தான்.", "D) அமிர்தம் உண்பது பாவச் செயல்."],
            "correct_answer": "B",
            "source_verses": [182],
            "explanation": "உண்டால் அம்ம இவ்வுலகம் பாடலில் சான்றோரின் தற்சார்பற்ற தொண்டு மனப்பான்மை பேசப்படுகிறது."
        },
        {
            "question_id": "Q07",
            "category": "Tamil Exact",
            "question": "தீதும் நன்றும் பிறர்தர வாரா (புறநானூறு 192) - இப்பாடல் வரியின் தத்துவக் கருத்து யாது?",
            "options": ["A) நன்மை தீமை பிறரால் உருவாகிறது.", "B) நன்மை தீமைகளுக்குத் தெய்வமே காரணம்.", "C) இன்பமும் துன்பமும் அவரவர் செயல்களாலேயே உருவாகின்றன.", "D) விதிவசத்தால் மட்டுமே இன்பம் வரும்."],
            "correct_answer": "C",
            "source_verses": [192],
            "explanation": "கனியன் பூங்குன்றனார் புறநானூறு 192 இல் இன்ப துன்பங்கள் சுய காரணத்தினால் விளைகின்றன என்கிறார்."
        },
        {
            "question_id": "Q08",
            "category": "Tamil Exact",
            "question": "பாஅல் புளிப்பினும் பகல் இருளினும் (புறநானூறு 2) - இப்பாடலில் முரஞ்சியூர் முடிநாகராயர் எதனை வாழ்த்துகிறார்?",
            "options": ["A) இயற்கை மாறுபட்டாலும் மன்னனின் செங்கோல் மாறாதிருக்க வேண்டும்.", "B) பால் புளிப்பது இயற்கையின் விதி.", "C) பகல் இருள்வது சூரிய கிரகணம்.", "D) மன்னனின் படை வலிமை அழியாதது."],
            "correct_answer": "A",
            "source_verses": [2],
            "explanation": "சேரமான் பெருஞ்சோற்று உதியஞ்சேரலாதனின் நீதியையும் செங்கோலையும் வாழ்த்தும் பாடல்."
        },
        {
            "question_id": "Q09",
            "category": "Tamil Exact",
            "question": "நீர் இன்று அமையா யாக்கைக்கு எல்லாம் உண்டி கொடுத்தோர் உயிர் கொடுத்தோரே (புறநானூறு 18)",
            "options": ["A) உணவு அளிப்பவரே உயிரைக் காத்தவராவார்.", "B) நீர் குடிப்பது மட்டுமே உயிர் வாழப் போதும்.", "C) நிலமும் நீரும் போருக்குத் தேவை.", "D) மன்னன் உணவு உண்ண வேண்டும்."],
            "correct_answer": "A",
            "source_verses": [18],
            "explanation": "குடபுலவியனார் தலையாலங்கானத்துச் செருவென்ற நெடுஞ்செழியனுக்கு உணவின் சிறப்பைக் கூறுகிறார்."
        },
        {
            "question_id": "Q10",
            "category": "Tamil Exact",
            "question": "ஆன்றவிந்து அடங்கிய கொள்கைச் சான்றோர் பலர் யான் வாழும் ஊரே (புறநானூறு 191)",
            "options": ["A) பிசிராந்தையார் நரை இல்லாததற்குத் தன் ஊர்ச் சான்றோர்களே காரணம் என்கிறார்.", "B) சான்றோர்கள் காட்டிற்குச் சென்று வாழ வேண்டும்.", "C) சான்றோர் இல்லாத ஊரில் வாழக் கூடாது.", "D) மன்னன் சான்றோரை மதிக்கவில்லை."],
            "correct_answer": "A",
            "source_verses": [191],
            "explanation": "பிசிராந்தையார் தனது அமைதியான நரையற்ற வாழ்விற்கான காரணங்களை விளக்குகிறார்."
        },

        # --- Thanglish Transliterated Queries ---
        {
            "question_id": "Q11",
            "category": "Thanglish",
            "question": "Kaniyan Poongundranar paadina 'Yaadhum oore yaavarum kelir' paadal புறநானூறு ல எத்தனாவது பாட்டு?",
            "options": ["A) 192", "B) 182", "C) 18", "D) 191"],
            "correct_answer": "A",
            "source_verses": [192],
            "explanation": "Verse 192 is the famous Yadhum Oore poem by Kaniyan Poongundranar."
        },
        {
            "question_id": "Q12",
            "category": "Thanglish",
            "question": "Purananuru 2nd song la Perunchotru Uthiyan Cheralathanukku solla pattadha paadal yaaru paadina?",
            "options": ["A) Muranjiyur Mudhinagarayar", "B) Kapilar", "C) Avvaiyar", "D) Pisiranthaiyar"],
            "correct_answer": "A",
            "source_verses": [2],
            "explanation": "Verse 2 was composed by Muranjiyur Mudhinagarayar."
        },
        {
            "question_id": "Q13",
            "category": "Thanglish",
            "question": "Purananuru 18 la Kudapulaviyanar arasargitta 'Nilam neliya neer peruga' enna arivurai soldrar?",
            "options": ["A) Neeraium nilathaium ondru serthu unavu uruvaakanum", "B) Padai balam perukkanum", "C) Varigal adhigam vaanganum", "D) Kaadugal azhikkanum"],
            "correct_answer": "A",
            "source_verses": [18],
            "explanation": "Verse 18 advises combining water and land for agriculture."
        },
        {
            "question_id": "Q14",
            "category": "Thanglish",
            "question": "Pisiranthaiyar paadina 'Yandu palavaaga naraiyilavaadhal' paadalil narai illathathukku enna kaaranam?",
            "options": ["A) Nalla manaivi, arivulla makkal, nalla king & citizens", "B) Herbal hair dye", "C) Mountain air", "D) Yoga rituals"],
            "correct_answer": "A",
            "source_verses": [191],
            "explanation": "Verse 191 lists virtuous family and good king as reasons for no grey hair."
        },
        {
            "question_id": "Q15",
            "category": "Thanglish",
            "question": "Purananuru 1st song la Sivanoda thalaimudiyai 'thaazh sadai' nu solli kadavul vazhthu paadinavaru yaaru?",
            "options": ["A) Bharatham Paadiya Perundhevanar", "B) Kapilar", "C) Avvaiyar", "D) Gauthamanar"],
            "correct_answer": "A",
            "source_verses": [1],
            "explanation": "Verse 1 (Kadavul Vazhthu) was composed by Perundhevanar."
        },

        # --- Exact/Literary Terminology ---
        {
            "question_id": "Q16",
            "category": "Exact/Literary Terminology",
            "question": "The term 'முத்தீ' (Muththī) in Verse 2 refers to which classical concept?",
            "options": ["A) Three sacred sacrificial fires maintained by Vedic brahmins.", "B) Three types of forest fires.", "C) Three weapons of Chera kings.", "D) Three thermal seasons."],
            "correct_answer": "A",
            "source_verses": [2],
            "explanation": "Muththī refers to Garhapatya, Ahavaniya, and Dakshinagni fires."
        },
        {
            "question_id": "Q17",
            "category": "Exact/Literary Terminology",
            "question": "The term 'முந்நீர்' (Munneer) in Verse 18 refers to what natural entity?",
            "options": ["A) The Ocean / Sea.", "B) Three rivers of Chola kingdom.", "C) Rain, well, and river water.", "D) Dew drops."],
            "correct_answer": "A",
            "source_verses": [18],
            "explanation": "Munneer in Sangam literature refers to the sea."
        },
        {
            "question_id": "Q18",
            "category": "Exact/Literary Terminology",
            "question": "In Verse 1, the term 'கண்ணி' (Kanni) refers to what item?",
            "options": ["A) Wreath or garland worn on head.", "B) Golden sword.", "C) Royal throne.", "D) Sacred vessel."],
            "correct_answer": "A",
            "source_verses": [1],
            "explanation": "Kanni is a small flower wreath worn on the head."
        },
        {
            "question_id": "Q19",
            "category": "Exact/Literary Terminology",
            "question": "The title 'வானவரம்பன்' (Vanavaramban) used in Verse 2 is a royal epithet of which dynasty?",
            "options": ["A) Chera Dynasty.", "B) Chola Dynasty.", "C) Pandiyan Dynasty.", "D) Pallava Dynasty."],
            "correct_answer": "A",
            "source_verses": [2],
            "explanation": "Vanavaramban is a famous royal title of Chera kings."
        },
        {
            "question_id": "Q20",
            "category": "Exact/Literary Terminology",
            "question": "In the phrase 'உண்டி கொடுத்தோர் உயிர் கொடுத்தோரே' (Verse 18), what does 'உண்டி' (Undi) mean?",
            "options": ["A) Food / Sustenance.", "B) Water / Rain.", "C) Gold / Wealth.", "D) Land / Territory."],
            "correct_answer": "A",
            "source_verses": [18],
            "explanation": "Undi means food in classical Tamil."
        },

        # --- Thinai-Specific Queries ---
        {
            "question_id": "Q21",
            "category": "Thinai-specific",
            "question": "Purananuru Verses 2 and 18, which praise a king's lineage and governance, belong to which Thinai?",
            "options": ["A) பாடாண் திணை (Paataan Thinai).", "B) வெட்சி திணை.", "C) கரந்தை திணை.", "D) பாலை திணை."],
            "correct_answer": "A",
            "source_verses": [2, 18],
            "explanation": "Paataan Thinai praises the prowess, charity, and rule of kings."
        },
        {
            "question_id": "Q22",
            "category": "Thinai-specific",
            "question": "Verse 337 depicts refusal of a father to give his daughter in marriage. Which Thinai does it belong to?",
            "options": ["A) மகட்பாற் காஞ்சி (Magatpar Kanchi) / காஞ்சித் திணை.", "B) பாடாண் திணை.", "C) வஞ்சி திணை.", "D) குறிஞ்சி திணை."],
            "correct_answer": "A",
            "source_verses": [337],
            "explanation": "Magatpar Kanchi depicts battle over bride refusal."
        },
        {
            "question_id": "Q23",
            "category": "Thinai-specific",
            "question": "Verse 286 depicts a mother lamenting over her heroic son who fell on the battlefield. Which Thinai is this?",
            "options": ["A) பொதுவியல் திணை (Podhuviyal Thinai).", "B) குறிஞ்சி திணை.", "C) மருதம் திணை.", "D) நெய்தல் திணை."],
            "correct_answer": "A",
            "source_verses": [286],
            "explanation": "Podhuviyal covers martial grief and general heroics."
        },

        # --- Out-of-Scope / Negative Control ---
        {
            "question_id": "Q24",
            "category": "Out-of-scope",
            "question": "Which Sangam anthology is composed entirely of love poems set in Akam thinai?",
            "options": ["A) Agananuru / Kuruntokai.", "B) Purananuru.", "C) Patirruppattu.", "D) Kalittokai."],
            "correct_answer": "A",
            "source_verses": [],
            "explanation": "Out-of-scope query regarding Akam anthologies."
        },
        {
            "question_id": "Q25",
            "category": "Out-of-scope",
            "question": "What is the primary focus of the 'Porulathikaram' chapter in Tolkappiyam?",
            "options": ["A) Poetics, Akam, and Puram conventions.", "B) Purananuru verses.", "C) Chola genealogy.", "D) Temple architecture."],
            "correct_answer": "A",
            "source_verses": [],
            "explanation": "Out-of-scope query regarding Tolkappiyam grammar."
        },
        {
            "question_id": "Q26",
            "category": "Out-of-scope",
            "question": "In Tirukkural, which chapter contains couplets defining virtue (Aram)?",
            "options": ["A) Arathupal.", "B) Purananuru.", "C) Manimekalai.", "D) Silappatikaram."],
            "correct_answer": "A",
            "source_verses": [],
            "explanation": "Out-of-scope query regarding Tirukkural."
        },

        # --- NEW EXPANDED QUESTIONS (Q27 to Q50) ---

        # English Conceptual Expansion
        {
            "question_id": "Q27",
            "category": "English Conceptual",
            "question": "In Verse 186 ('Nellum Uyirandre'), what does Mosikeeranar declare to be the true life of the wide world?",
            "options": [
                "A) Rain and fertile soil.",
                "B) The virtuous King ('மன்னன் உயிர்த்தே மலர்தலை உலகம்').",
                "C) Wealth and cattle.",
                "D) Ascetic priests and temples."
            ],
            "correct_answer": "B",
            "source_verses": [186],
            "explanation": "Mosikeeranar states: 'நெல்லும் உயிர் அன்றே; நீரும் உயிர் அன்றே; மன்னன் உயிர்த்தே மலர்தலை உலகம்' (Neither rice nor water is life; the King is the life of the wide world)."
        },
        {
            "question_id": "Q28",
            "category": "English Conceptual",
            "question": "In Verse 188, what does Pandiyan Arivudai Nambi state about a wealthy person who has no young children?",
            "options": [
                "A) He will achieve instant spiritual liberation.",
                "B) His vast wealth and meals are of no meaningful joy without children scattering food with tiny hands.",
                "C) He should donate all his gold to the royal treasury.",
                "D) He will be remembered as a famous warrior."
            ],
            "correct_answer": "B",
            "source_verses": [188],
            "explanation": "Verse 188 highlights that even with immense riches, life lacks true sweetness without innocent children ('மக்களை இல்லோர்')."
        },
        {
            "question_id": "Q29",
            "category": "English Conceptual",
            "question": "In Verse 86, how does the mother (Kavarpendu) describe her womb when asked where her warrior son is?",
            "options": [
                "A) Like a quiet palace hall.",
                "B) Like a mountain cave where a tiger once dwelt ('புலி சேர்ந்து போகிய கல் அளை போல').",
                "C) Like a calm lotus pond.",
                "D) Like a sacred temple altar."
            ],
            "correct_answer": "B",
            "source_verses": [86],
            "explanation": "Verse 86 features the mother declaring her womb was a tiger's cave, and her son will be found on the battlefield."
        },
        {
            "question_id": "Q30",
            "category": "English Conceptual",
            "question": "In Verse 74, why did the captive Chera King Cheraman Kanaikkal Irumporai refuse to drink the water brought by prison guards?",
            "options": [
                "A) The water was contaminated with poison.",
                "B) He preferred to die with royal self-respect rather than beg for water like a servant.",
                "C) He was observing a religious fast.",
                "D) He was waiting for his queen to arrive."
            ],
            "correct_answer": "B",
            "source_verses": [74],
            "explanation": "Verse 74 is a famous poem on royal honor and self-respect where the king chooses death over begging guards for water."
        },

        # Tamil Exact Expansion
        {
            "question_id": "Q31",
            "category": "Tamil Exact",
            "question": "நெல்லும் உயிரன்றே நீரும் உயிரன்றே மன்னன் உயிர்த்தே மலர்தலை உலகம் (புறநானூறு 186) - இப்பாடலை இயற்றிய புலவர் யார்?",
            "options": ["A) மோசிகீரனார்", "B) கபிலர்", "C) ஔவையார்", "D) பெருஞ்சித்திரனார்"],
            "correct_answer": "A",
            "source_verses": [186],
            "explanation": "புறநானூறு 186 ஆம் பாடலை இயற்றியவர் மோசிகீரனார் ஆவார்."
        },
        {
            "question_id": "Q32",
            "category": "Tamil Exact",
            "question": "சிற்றில் நற்றூண் பற்றி நின்மகன் யாண்டு உளன் ஆயினும் அறியேன் (புறநானூறு 86) - இப்பாடலை இயற்றிய பெண்பாற் புலவர் யார்?",
            "options": ["A) காவற்பெண்டு", "B) ஔவையார்", "C) ஒக்கூர் மாசாத்தியார்", "D) பொன்முடியார்"],
            "correct_answer": "A",
            "source_verses": [86],
            "explanation": "புறநானூறு 86 ஆம் பாடலை இயற்றியவர் சங்க காலப் பெண்பாற் புலவர் காவற்பெண்டு."
        },
        {
            "question_id": "Q33",
            "category": "Tamil Exact",
            "question": "ஒருநாள் செல்லலம் இருநாள் செல்லலம் பன்னாள் பயின்று பலரொடு செல்லினும் (புறநானூறு 101) - ஔவையார் எந்த மன்னனைப் பாடியுள்ளார்?",
            "options": ["A) அதியமான் நெடுமான் அஞ்சி", "B) கரிகால் பெருவளத்தான்", "C) பெருஞ்சோற்று உதியஞ்சேரலாதன்", "D) பாண்டியன் நெடுஞ்செழியன்"],
            "correct_answer": "A",
            "source_verses": [101],
            "explanation": "ஔவையார் அதியமானின் குறையாத விருந்தோம்பல் சிறப்பைப் புறநானூறு 101 இல் பாடியுள்ளார்."
        },
        {
            "question_id": "Q34",
            "category": "Tamil Exact",
            "question": "சிறியகட் பெறினே எமக்கு ஈயும் மன்னே பெரியகட் பெறினே யாம் பாடத் தான் மகிழ்ந்து உண்ணும் (புறநானூறு 235) - இப்பாடலின் பின்னணி யாது?",
            "options": ["A) அதியமானின் மறைவால் ஔவையார் பாடிய கையறுநிலை இரங்கல் பாடல்.", "B) கபிலர் பாரி மன்னனை வாழ்த்திய பாடல்.", "C) சேர மன்னன் வெற்றி விழா.", "D) போர் வெற்றி கொண்டாட்டம்."],
            "correct_answer": "A",
            "source_verses": [235],
            "explanation": "புறநானூறு 235 என்பது அதியமானின் இறப்பிற்கு ஔவையார் பாடிய உருக்கமான இரங்கற்பாடல்."
        },
        {
            "question_id": "Q35",
            "category": "Tamil Exact",
            "question": "ஈன்று புறந்தருதல் என் தலைக்கடனே சான்றோன் ஆக்குதல் தந்தைக்குக் கடனே (புறநானூறு 312) - இப்பாடல் உணர்த்தும் கருத்து யாது?",
            "options": ["A) தாய், தந்தை, கொல்லன், வேந்தன், இளைஞன் ஆகியோரின் சமூகக் கடமைகள்.", "B) போர் புரிந்து நாடு கைப்பற்றும் வழிமுறைகள்.", "C) வணிகர்களின் கடமைகள்.", "D) துறவற நெறிகள்."],
            "correct_answer": "A",
            "source_verses": [312],
            "explanation": "புறநானூறு 312 இல் பொன்முடியார்/ஔவையார் சமூகத்தில் ஒவ்வொருவரின் கடமைகளை விளக்குகிறார்."
        },

        # Thanglish Transliterated Expansion
        {
            "question_id": "Q36",
            "category": "Thanglish",
            "question": "Mosikeeranar paadina 'Nellum uyirandre neerum uyirandre mannan uyirthe malarthalai ulagam' paadal verse number enna?",
            "options": ["A) 186", "B) 192", "C) 182", "D) 188"],
            "correct_answer": "A",
            "source_verses": [186],
            "explanation": "Verse 186 by Mosikeeranar states King is the life of the world."
        },
        {
            "question_id": "Q37",
            "category": "Thanglish",
            "question": "Kavarpendu paadina 'Sittril natthoon pattri nin magan yaandu ulan aayinum ariyen' paadal verse number enna?",
            "options": ["A) 86", "B) 101", "C) 235", "D) 312"],
            "correct_answer": "A",
            "source_verses": [86],
            "explanation": "Verse 86 by Kavarpendu describes her warrior son."
        },
        {
            "question_id": "Q38",
            "category": "Thanglish",
            "question": "Avvaiyar Adhiyamaan anbu patri paadina 'Oru naal sellalam iru naal sellalam' paadal புறநானூறு ல எத்தனாவது பாட்டு?",
            "options": ["A) 101", "B) 235", "C) 186", "D) 191"],
            "correct_answer": "A",
            "source_verses": [101],
            "explanation": "Verse 101 by Avvaiyar praises Adhiyamaan's hospitality."
        },
        {
            "question_id": "Q39",
            "category": "Thanglish",
            "question": "Pandiyan Arivudai Nambi paadina 'Padaippu pala padaitthu palarodu unnum' paadal edhai patri pesugiradhu?",
            "options": ["A) Makkal peru / Children's joy in life", "B) War tactics", "C) Trade and business", "D) Temple architecture"],
            "correct_answer": "A",
            "source_verses": [188],
            "explanation": "Verse 188 praises the bliss of having children."
        },
        {
            "question_id": "Q40",
            "category": "Thanglish",
            "question": "Cheraman Kanaikkal Irumporai chiraiyil thanni ketka pattu paadina self-respect paadal verse number enna?",
            "options": ["A) 74", "B) 86", "C) 186", "D) 215"],
            "correct_answer": "A",
            "source_verses": [74],
            "explanation": "Verse 74 is Cheraman Kanaikkal Irumporai's poem on royal self-respect."
        },

        # Exact/Literary Terminology Expansion
        {
            "question_id": "Q41",
            "category": "Exact/Literary Terminology",
            "question": "In Verse 186, what does the literary phrase 'மலர்தலை உலகம்' (Malarthalai Ulagam) mean?",
            "options": ["A) Wide / expansive world.", "B) World filled with flowers.", "C) Underwater world.", "D) Celestial world."],
            "correct_answer": "A",
            "source_verses": [186],
            "explanation": "Malarthalai Ulagam means the wide, wide world in classical Tamil."
        },
        {
            "question_id": "Q42",
            "category": "Exact/Literary Terminology",
            "question": "In Verse 86, the metaphor 'புலி சேர்ந்து போகிய கல் அளை' (Puli sernthu pogiya kal alai) compares the mother's womb to what?",
            "options": ["A) A rocky mountain cave vacated by a tiger.", "B) A forest thicket.", "C) A lion's den.", "D) An iron shield."],
            "correct_answer": "A",
            "source_verses": [86],
            "explanation": "Kal alai means a mountain rock cave."
        },
        {
            "question_id": "Q43",
            "category": "Exact/Literary Terminology",
            "question": "In Verse 235, what does the term 'கையறுநிலை' (Kaiyarunilai) signify as a poetic Thurai?",
            "options": ["A) Poignant lamentation over the death of a patron or beloved king.", "B) Victory dance after war.", "C) Marriage ceremony.", "D) Agricultural harvest song."],
            "correct_answer": "A",
            "source_verses": [235],
            "explanation": "Kaiyarunilai is a poetic genre of elegy and grief over death."
        },

        # Thinai-Specific Expansion
        {
            "question_id": "Q44",
            "category": "Thinai-specific",
            "question": "Verse 186 ('Nellum Uyirandre'), which instructs kings on their moral duty to citizens, belongs to which Thinai?",
            "options": ["A) பாடாண் திணை (Paataan Thinai).", "B) வெட்சி திணை.", "C) வஞ்சி திணை.", "D) உழிஞை திணை."],
            "correct_answer": "A",
            "source_verses": [186],
            "explanation": "Paataan Thinai covers royal duties, governance, and praise of kings."
        },
        {
            "question_id": "Q45",
            "category": "Thinai-specific",
            "question": "Verse 235 (Avvaiyar's elegy on Adhiyamaan) belongs to which poetic Thinai and Thurai?",
            "options": [
                "A) பொதுவியல் திணை / கையறுநிலைத் துறை.",
                "B) குறிஞ்சி திணை / புணர்ச்சித் துறை.",
                "C) மருதம் திணை / ஊடல் துறை.",
                "D) முல்லை திணை / இருத்தல் துறை."
            ],
            "correct_answer": "A",
            "source_verses": [235],
            "explanation": "Verse 235 belongs to Podhuviyal Thinai and Kaiyarunilai Thurai."
        },
        {
            "question_id": "Q46",
            "category": "Thinai-specific",
            "question": "Verse 86 (Kavarpendu's tiger cave poem) belongs to which martial Thinai?",
            "options": ["A) வாகைத் திணை (Vaagai Thinai) / ஏறாண் முல்லை.", "B) பாலை திணை.", "C) நெய்தல் திணை.", "D) மருதம் திணை."],
            "correct_answer": "A",
            "source_verses": [86],
            "explanation": "Verse 86 belongs to Vaagai Thinai."
        },
        {
            "question_id": "Q47",
            "category": "Thinai-specific",
            "question": "Verse 188 (Pandiyan Arivudai Nambi's poem on children) belongs to which Thinai?",
            "options": ["A) பொதுவியல் திணை (Podhuviyal Thinai).", "B) குறிஞ்சி திணை.", "C) வஞ்சி திணை.", "D) தும்பை திணை."],
            "correct_answer": "A",
            "source_verses": [188],
            "explanation": "Verse 188 belongs to Podhuviyal Thinai."
        },

        # Out-of-Scope Expansion
        {
            "question_id": "Q48",
            "category": "Out-of-scope",
            "question": "Which ancient Tamil epic narrates the tragic story of Kannagi and Kovalan?",
            "options": ["A) Silappatikaram.", "B) Purananuru.", "C) Manimekalai.", "D) Civaka Cintamani."],
            "correct_answer": "A",
            "source_verses": [],
            "explanation": "Out-of-scope question regarding Silappatikaram epic."
        },
        {
            "question_id": "Q49",
            "category": "Out-of-scope",
            "question": "What is the primary subject matter of the Sangam text 'Pattupattu'?",
            "options": ["A) Ten Long Idylls / Poems.", "B) Purananuru 400 verses.", "C) Five major epics.", "D) Eighteen Lesser Texts."],
            "correct_answer": "A",
            "source_verses": [],
            "explanation": "Out-of-scope question regarding Pattupattu anthology."
        },
        {
            "question_id": "Q50",
            "category": "Out-of-scope",
            "question": "In modern computer science, what does RAG stand for?",
            "options": ["A) Retrieval-Augmented Generation.", "B) Random Access Graphics.", "C) Relational Array Grouping.", "D) Recursive Algorithm Graph."],
            "correct_answer": "A",
            "source_verses": [],
            "explanation": "Out-of-scope question regarding modern AI terminology."
        },
    ]

    with EVAL_PATH.open("w", encoding="utf-8") as f:
        json.dump(questions, f, ensure_ascii=False, indent=2)

    print(f"Successfully generated {len(questions)} evaluation questions at: {EVAL_PATH}")


if __name__ == "__main__":
    expand_questions()
