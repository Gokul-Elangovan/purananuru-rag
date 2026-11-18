import json
import os
import sys
from pathlib import Path
from collections import defaultdict

# Setup paths
_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent
EVALUATION_FILE = PROJECT_ROOT / "data" / "evaluation_questions.json"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Fix encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["JINA_API_KEY"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

from dotenv import load_dotenv
load_dotenv(BACKEND_DIR / ".env")

from app.database import SessionLocal
from app.rag.hybrid_retrieval import HybridRetrievalService
from app.rag.query_processing import QueryProcessor
from app.utils.text_normalizer import normalize_text

# Subclass to expose full pre-truncation hybrid candidate pool
class DiagnosticRetrievalService(HybridRetrievalService):
    def search_diagnostic(self, query, transliterated_query=None, script_type="unknown", poet=None, thinai=None):
        normalized_query = normalize_text(query) or query
        lex_query = transliterated_query if transliterated_query else normalized_query

        # 1. Dual Dense Search
        dense_results = self.dense_search(normalized_query, limit=50, poet=poet, thinai=thinai)
        if transliterated_query and transliterated_query != normalized_query:
            dense_results_translit = self.dense_search(transliterated_query, limit=50, poet=poet, thinai=thinai)
            dense_dict = {r["verse_id"]: r for r in dense_results}
            for r in dense_results_translit:
                vid = r["verse_id"]
                if vid not in dense_dict or r["similarity"] > dense_dict[vid]["similarity"]:
                    dense_dict[vid] = r
            dense_results = list(dense_dict.values())

        # 2. Lexical Search
        lexical_results = self.lexical_search(lex_query, limit=50, poet=poet, thinai=thinai)

        # 3. Dynamic Intent-Based Weighting
        if script_type == "tamil":
            dense_weight = 0.4
            keyword_weight = 0.6
        else:
            dense_weight = 0.85
            keyword_weight = 0.15

        # 4. Normalize Scores
        dense_scores = {}
        if dense_results:
            max_d = max(r["similarity"] for r in dense_results)
            min_d = min(r["similarity"] for r in dense_results)
            diff_d = max_d - min_d
            for r in dense_results:
                vid = r["verse_id"]
                if diff_d > 0:
                    dense_scores[vid] = (r["similarity"] - min_d) / diff_d
                elif max_d > 0:
                    dense_scores[vid] = 1.0
                else:
                    dense_scores[vid] = 0.0

        lexical_scores = {}
        if lexical_results:
            max_l = max(r["lexical_score"] for r in lexical_results)
            min_l = min(r["lexical_score"] for r in lexical_results)
            diff_l = max_l - min_l
            for r in lexical_results:
                vid = r["verse_id"]
                if diff_l > 0:
                    lexical_scores[vid] = (r["lexical_score"] - min_l) / diff_l
                elif max_l > 0:
                    lexical_scores[vid] = 1.0
                else:
                    lexical_scores[vid] = 0.0

        verse_details = {}
        for rank, r in enumerate(sorted(dense_results, key=lambda x: x["similarity"], reverse=True), start=1):
            vid = r["verse_id"]
            verse_details[vid] = {
                **r,
                "dense_rank": rank,
                "lexical_rank": None,
                "norm_dense_score": dense_scores.get(vid, 0.0),
                "norm_lexical_score": 0.0,
            }

        for rank, r in enumerate(lexical_results, start=1):
            vid = r["verse_id"]
            if vid in verse_details:
                verse_details[vid]["lexical_rank"] = rank
                verse_details[vid]["lexical_score"] = r["lexical_score"]
                verse_details[vid]["norm_lexical_score"] = lexical_scores.get(vid, 0.0)
            else:
                verse_details[vid] = {
                    **r,
                    "similarity": 0.0,
                    "dense_rank": None,
                    "lexical_rank": rank,
                    "norm_dense_score": 0.0,
                    "norm_lexical_score": lexical_scores.get(vid, 0.0),
                }

        hybrid_scores = {}
        for vid, details in verse_details.items():
            h_score = (dense_weight * details["norm_dense_score"] + keyword_weight * details["norm_lexical_score"])
            hybrid_scores[vid] = h_score
            details["hybrid_score"] = h_score

        sorted_vids = sorted(hybrid_scores.keys(), key=lambda vid: hybrid_scores[vid], reverse=True)
        final_results = [verse_details[vid] for vid in sorted_vids] # No truncation
        
        return final_results

def classify_failure(dense_rank, lexical_rank, hybrid_rank):
    d_found = dense_rank is not None
    l_found = lexical_rank is not None

    if not d_found and not l_found:
        return "BOTH_MISS"
    if d_found and not l_found:
        return "DENSE_ONLY_FINDS"
    if l_found and not d_found:
        return "LEXICAL_ONLY_FINDS"

    if dense_rank <= 5 and hybrid_rank > dense_rank and (lexical_rank > dense_rank):
        return "DENSE_WINS_HYBRID_LOSES"
    if lexical_rank <= 5 and hybrid_rank > lexical_rank and (dense_rank > lexical_rank):
        return "LEXICAL_WINS_HYBRID_LOSES"
        
    if dense_rank > 5 and lexical_rank > 5:
        return "BOTH_RETRIEVERS_FIND_BUT_LOW_RANK"

    return "OTHER"

def main():
    with open(EVALUATION_FILE, 'r', encoding='utf-8') as f:
        questions = json.load(f)
        
    qs = [q for q in questions if q['category'] == 'English Conceptual']
    print(f"Loaded {len(qs)} English Conceptual questions.")

    db = SessionLocal()
    retrieval_service = DiagnosticRetrievalService(db)
    processor = QueryProcessor()
    
    diagnostic_results = []
    
    metrics = {
        'dense': {'hit1': 0, 'hit3': 0, 'hit5': 0, 'hit10': 0, 'hit50': 0},
        'lexical': {'hit1': 0, 'hit3': 0, 'hit5': 0, 'hit10': 0, 'hit50': 0},
        'hybrid': {'hit1': 0, 'hit3': 0, 'hit5': 0, 'hit10': 0, 'hit50': 0}
    }
    
    for q in qs:
        qid = q['question_id']
        text = q['question']
        expected = q.get('source_verses', [])
        
        if not expected:
            continue
            
        processed = processor.process(text)
        results = retrieval_service.search_diagnostic(
            query=processed.normalized_query,
            transliterated_query=processed.transliterated_query,
            script_type=processed.script,
            poet=processed.extracted_author,
            thinai=processed.extracted_thinai
        )
        
        exp_v = expected[0]
        
        d_rank, l_rank, h_rank = None, None, None
        
        dense_sorted = sorted([r for r in results if r['dense_rank'] is not None], key=lambda x: x['dense_rank'])
        for rank, r in enumerate(dense_sorted, 1):
            if r['verse_number'] == exp_v:
                d_rank = rank
                break
                
        lexical_sorted = sorted([r for r in results if r['lexical_rank'] is not None], key=lambda x: x['lexical_rank'])
        for rank, r in enumerate(lexical_sorted, 1):
            if r['verse_number'] == exp_v:
                l_rank = rank
                break
                
        for rank, r in enumerate(results, 1):
            if r['verse_number'] == exp_v:
                h_rank = rank
                break
                
        if d_rank:
            if d_rank == 1: metrics['dense']['hit1'] += 1
            if d_rank <= 3: metrics['dense']['hit3'] += 1
            if d_rank <= 5: metrics['dense']['hit5'] += 1
            if d_rank <= 10: metrics['dense']['hit10'] += 1
            if d_rank <= 50: metrics['dense']['hit50'] += 1
            
        if l_rank:
            if l_rank == 1: metrics['lexical']['hit1'] += 1
            if l_rank <= 3: metrics['lexical']['hit3'] += 1
            if l_rank <= 5: metrics['lexical']['hit5'] += 1
            if l_rank <= 10: metrics['lexical']['hit10'] += 1
            if l_rank <= 50: metrics['lexical']['hit50'] += 1
            
        if h_rank:
            if h_rank == 1: metrics['hybrid']['hit1'] += 1
            if h_rank <= 3: metrics['hybrid']['hit3'] += 1
            if h_rank <= 5: metrics['hybrid']['hit5'] += 1
            if h_rank <= 10: metrics['hybrid']['hit10'] += 1
            if h_rank <= 50: metrics['hybrid']['hit50'] += 1
            
        diagnostic_results.append({
            "question_id": qid,
            "expected_verse": exp_v,
            "dense_rank": d_rank,
            "lexical_rank": l_rank,
            "hybrid_rank": h_rank
        })
        
    db.close()
    
    print("\n" + "="*80)
    print("ENGLISH CONCEPTUAL DIAGNOSTIC (9 Queries)")
    print("="*80)
    print(f"Dense   Hit@1: {metrics['dense']['hit1']}/9, Hit@3: {metrics['dense']['hit3']}/9, Hit@5: {metrics['dense']['hit5']}/9, Hit@10: {metrics['dense']['hit10']}/9, Hit@50: {metrics['dense']['hit50']}/9")
    print(f"Lexical Hit@1: {metrics['lexical']['hit1']}/9, Hit@3: {metrics['lexical']['hit3']}/9, Hit@5: {metrics['lexical']['hit5']}/9, Hit@10: {metrics['lexical']['hit10']}/9, Hit@50: {metrics['lexical']['hit50']}/9")
    print(f"Hybrid  Hit@1: {metrics['hybrid']['hit1']}/9, Hit@3: {metrics['hybrid']['hit3']}/9, Hit@5: {metrics['hybrid']['hit5']}/9, Hit@10: {metrics['hybrid']['hit10']}/9, Hit@50: {metrics['hybrid']['hit50']}/9")
    print("\n--- Question Breakdown ---")
    print(f"{'QID':<5} | {'Exp':<5} | {'Dense':<6} | {'Lexical':<7} | {'Hybrid':<6} | {'Top50?'}")
    print("-"*55)
    for res in diagnostic_results:
        d = str(res['dense_rank']) if res['dense_rank'] else 'None'
        l = str(res['lexical_rank']) if res['lexical_rank'] else 'None'
        h = str(res['hybrid_rank']) if res['hybrid_rank'] else 'None'
        t50 = "Yes" if res['hybrid_rank'] and res['hybrid_rank'] <= 50 else "No"
        print(f"{res['question_id']:<5} | {res['expected_verse']:<5} | {d:<6} | {l:<7} | {h:<6} | {t50}")

if __name__ == "__main__":
    main()
