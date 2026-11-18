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

from dotenv import load_dotenv
load_dotenv(BACKEND_DIR / ".env")

from app.database import SessionLocal
from app.rag.hybrid_retrieval import HybridRetrievalService, DENSE_CANDIDATES, KEYWORD_CANDIDATES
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

    # Both found
    # Check if one was strong and hybrid pushed it down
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
        
    tamil_casual_qs = [q for q in questions if q['category'] == 'Tamil Casual']
    print(f"Loaded {len(tamil_casual_qs)} Tamil Casual questions.")

    db = SessionLocal()
    retrieval_service = DiagnosticRetrievalService(db)
    processor = QueryProcessor()
    
    diagnostic_results = []
    
    # Metrics
    metrics = {
        'dense': {'hit1': 0, 'hit5': 0, 'hit10': 0, 'hit50': 0},
        'lexical': {'hit1': 0, 'hit5': 0, 'hit10': 0, 'hit50': 0},
        'hybrid': {'hit1': 0, 'hit5': 0, 'hit10': 0, 'hit50': 0}
    }
    
    failure_counts = defaultdict(int)
    special_investigations = []

    for q in tamil_casual_qs:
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
        
        # Analyze first expected verse
        exp_v = expected[0]
        
        d_rank, l_rank, h_rank = None, None, None
        d_score, l_score = None, None
        nd_score, nl_score, h_score = None, None, None
        
        # Calculate ranks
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
                d_score = r.get('similarity')
                l_score = r.get('lexical_score')
                nd_score = r.get('norm_dense_score')
                nl_score = r.get('norm_lexical_score')
                h_score = r.get('hybrid_score')
                break
                
        # Metrics update
        if d_rank:
            if d_rank == 1: metrics['dense']['hit1'] += 1
            if d_rank <= 5: metrics['dense']['hit5'] += 1
            if d_rank <= 10: metrics['dense']['hit10'] += 1
            if d_rank <= 50: metrics['dense']['hit50'] += 1
            
        if l_rank:
            if l_rank == 1: metrics['lexical']['hit1'] += 1
            if l_rank <= 5: metrics['lexical']['hit5'] += 1
            if l_rank <= 10: metrics['lexical']['hit10'] += 1
            if l_rank <= 50: metrics['lexical']['hit50'] += 1
            
        if h_rank:
            if h_rank == 1: metrics['hybrid']['hit1'] += 1
            if h_rank <= 5: metrics['hybrid']['hit5'] += 1
            if h_rank <= 10: metrics['hybrid']['hit10'] += 1
            if h_rank <= 50: metrics['hybrid']['hit50'] += 1
            
        failure_class = None
        if not h_rank or h_rank > 1:
            failure_class = classify_failure(d_rank, l_rank, h_rank)
            failure_counts[failure_class] += 1
            
            # Special investigation
            if h_rank and h_rank > 1 and ((d_rank and d_rank <= 5) or (l_rank and l_rank <= 5)):
                special_investigations.append({
                    "question_id": qid,
                    "question": text,
                    "expected": exp_v,
                    "dense_rank": d_rank, "dense_score": d_score, "nd_score": nd_score,
                    "lex_rank": l_rank, "lex_score": l_score, "nl_score": nl_score,
                    "hybrid_rank": h_rank, "hybrid_score": h_score,
                    "reasoning": f"Hybrid fusion demoted this because dense was {nd_score:.4f} (wt 0.4) and lex was {nl_score:.4f} (wt 0.6)."
                })

        diagnostic_results.append({
            "question_id": qid,
            "question": text,
            "expected_verse": exp_v,
            "dense_rank": d_rank,
            "lexical_rank": l_rank,
            "hybrid_rank": h_rank,
            "dense_score": d_score,
            "lexical_score": l_score,
            "normalized_dense_score": nd_score,
            "normalized_lexical_score": nl_score,
            "hybrid_score": h_score,
            "failure_class": failure_class
        })
        
    db.close()
    
    report = {
        "metrics": metrics,
        "failure_counts": failure_counts,
        "special_investigations": special_investigations,
        "results": diagnostic_results
    }
    
    out_file = BACKEND_DIR / "reports" / "tamil_casual_retrieval_diagnostic.json"
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        
    print(f"Diagnostic saved to {out_file}")

if __name__ == "__main__":
    main()
