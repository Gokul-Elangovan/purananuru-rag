import json
import re
import os
import sys
from pathlib import Path
from sqlalchemy.orm import Session
from difflib import SequenceMatcher

_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Fix encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv(BACKEND_DIR / ".env")

from app.database import SessionLocal
from app.models import Verse

def contains_tamil(text):
    return any(0x0B80 <= ord(c) <= 0x0BFF for c in text)

def contains_latin(text):
    return any(c.isascii() and c.isalpha() for c in text)

def extract_features(q, db):
    qid = q['question_id']
    cat = q['category']
    text = q['question']
    
    char_len = len(text)
    words = text.split()
    word_len = len(words)
    
    has_tamil = contains_tamil(text)
    has_latin = contains_latin(text)
    has_quotes = bool(re.search(r'["\']', text))
    has_numbers = bool(re.search(r'\d+', text))
    has_explicit_verse = bool(re.search(r'புறநானூறு\s*\d+', text))
    
    interrogatives = ["எது", "யார்", "யாரு", "என்ன", "எந்த", "எத்தனை", "யாது", "எதனை"]
    has_interrogative = any(i in text for i in interrogatives)
    
    meaning_words = ["பொருள்", "தத்துவம்", "கருத்து", "விளக்கம்", "பின்னணி"]
    has_meaning = any(w in text for w in meaning_words)
    
    casual_words = ["சொல்ற", "சொல்றாங்க", "சொன்ன", "பத்தி", "இருக்காங்க", "ஆச்சுன்னு", "பாடினாரு", "பாடினாங்க"]
    has_casual = any(w in text for w in casual_words)
    
    literary_words = ["இப்பாடல்", "இப்பாடலில்", "வரியின்", "புலவர்", "இயற்றிய", "பாடலை", "பாடியுள்ளார்"]
    has_literary = any(w in text for w in literary_words)
    
    # Lexical overlap with verse
    expected_verses = q.get('source_verses', [])
    verse_text = ""
    overlap_pct = 0.0
    has_exact_phrase = False
    longest_phrase = ""
    
    if expected_verses:
        v_num = expected_verses[0]
        verse = db.query(Verse).filter(Verse.verse_number == v_num).first()
        if verse:
            verse_text = verse.text_original
            
            # Simple word overlap
            q_words = set(re.findall(r'\b\w+\b', text))
            v_words = set(re.findall(r'\b\w+\b', verse_text))
            
            if q_words:
                overlap = q_words.intersection(v_words)
                overlap_pct = len(overlap) / len(q_words) * 100
                
            # Exact phrase check (naive longest common substring)
            # We strip spaces and punctuation for a better match, but SequenceMatcher works on strings.
            sm = SequenceMatcher(None, text.replace(" ", ""), verse_text.replace(" ", ""))
            match = sm.find_longest_match(0, len(text.replace(" ", "")), 0, len(verse_text.replace(" ", "")))
            if match.size >= 10: # threshold of 10 chars
                has_exact_phrase = True
                
            # Better exact phrase: Check if any 3+ word sequence in query is in verse text
            for i in range(len(words) - 2):
                phrase = " ".join(words[i:i+3])
                phrase_clean = re.sub(r'[^\w\s]', '', phrase)
                if phrase_clean and phrase_clean in re.sub(r'[^\w\s]', '', verse_text):
                    has_exact_phrase = True
                    break
    
    return {
        "id": qid,
        "cat": cat,
        "text": text,
        "char_len": char_len,
        "word_len": word_len,
        "has_tamil": has_tamil,
        "has_latin": has_latin,
        "has_quotes": has_quotes,
        "has_numbers": has_numbers,
        "has_explicit_verse": has_explicit_verse,
        "has_interrogative": has_interrogative,
        "has_meaning": has_meaning,
        "has_casual": has_casual,
        "has_literary": has_literary,
        "has_exact_phrase": has_exact_phrase,
        "overlap_pct": overlap_pct
    }

def main():
    db = SessionLocal()
    with open(PROJECT_ROOT / "data" / "evaluation_questions.json", 'r', encoding='utf-8') as f:
        questions = json.load(f)
        
    target_qs = [q for q in questions if q['category'] in ('Tamil Exact', 'Tamil Casual')]
    
    features = [extract_features(q, db) for q in target_qs]
    
    # Calculate aggregates
    print("Aggregate Features:")
    categories = ['Tamil Exact', 'Tamil Casual']
    for cat in categories:
        cat_feats = [f for f in features if f['cat'] == cat]
        count = len(cat_feats)
        print(f"\n{cat} (Total: {count})")
        print(f"Char Length (Avg): {sum(f['char_len'] for f in cat_feats)/count:.1f}")
        print(f"Word Length (Avg): {sum(f['word_len'] for f in cat_feats)/count:.1f}")
        print(f"Has Quotes: {sum(f['has_quotes'] for f in cat_feats)}")
        print(f"Has Numbers: {sum(f['has_numbers'] for f in cat_feats)}")
        print(f"Has Explicit Verse Ref: {sum(f['has_explicit_verse'] for f in cat_feats)}")
        print(f"Has Interrogative: {sum(f['has_interrogative'] for f in cat_feats)}")
        print(f"Has Meaning Request: {sum(f['has_meaning'] for f in cat_feats)}")
        print(f"Has Casual Wording: {sum(f['has_casual'] for f in cat_feats)}")
        print(f"Has Literary Terminology: {sum(f['has_literary'] for f in cat_feats)}")
        print(f"Has Exact Verse Phrase: {sum(f['has_exact_phrase'] for f in cat_feats)}")
        print(f"Avg Lexical Overlap: {sum(f['overlap_pct'] for f in cat_feats)/count:.1f}%")

    print("\n--- QUERY LEVEL TABLE ---")
    print(f"{'ID':<5} | {'Category':<15} | {'WordLen':<7} | {'Ques':<4} | {'Exact':<5} | {'Lit':<3} | {'Cas':<3} | {'Query'}")
    for f in features:
        print(f"{f['id']:<5} | {f['cat']:<15} | {f['word_len']:<7} | {str(f['has_interrogative']):<4} | {str(f['has_exact_phrase']):<5} | {str(f['has_literary']):<3} | {str(f['has_casual']):<3} | {f['text']}")

    db.close()

if __name__ == "__main__":
    main()
