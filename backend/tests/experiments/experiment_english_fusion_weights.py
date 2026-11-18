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

class DiagnosticRetrievalService(HybridRetrievalService):
    def get_raw_scores(self, query, transliterated_query=None, poet=None, thinai=None):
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

        # 4. Normalize Scores (Min-Max)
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
                verse_details[vid]["norm_lexical_score"] = lexical_scores.get(vid, 0.0)
            else:
                verse_details[vid] = {
                    **r,
                    "dense_rank": None,
                    "lexical_rank": rank,
                    "norm_dense_score": 0.0,
                    "norm_lexical_score": lexical_scores.get(vid, 0.0),
                }

        return verse_details

def apply_fusion(verse_details, dense_wt, lex_wt):
    for vid, details in verse_details.items():
        details["hybrid_score"] = (dense_wt * details["norm_dense_score"]) + (lex_wt * details["norm_lexical_score"])
    
    # Sort descending by hybrid_score
    sorted_vids = sorted(verse_details.keys(), key=lambda v: verse_details[v]["hybrid_score"], reverse=True)
    
    # Assign hybrid ranks (1-based)
    for rank, vid in enumerate(sorted_vids, 1):
        verse_details[vid]["hybrid_rank"] = rank
        
    return verse_details

def main():
    with open(EVALUATION_FILE, 'r', encoding='utf-8') as f:
        questions = json.load(f)
        
    qs = [q for q in questions if q['category'] == 'English Conceptual']
    
    db = SessionLocal()
    retrieval_service = DiagnosticRetrievalService(db)
    processor = QueryProcessor()
    
    experiments = {
        "E0": (0.85, 0.15),
        "E1": (0.75, 0.25),
        "E2": (0.60, 0.40),
        "E3": (0.50, 0.50),
        "E4": (0.40, 0.60),
        "E5": (0.30, 0.70),
        "E6": (0.00, 1.00)
    }
    
    results_by_exp = {exp: [] for exp in experiments}
    candidate_recall_count = 0
    total_qs = len(qs)
    
    query_data = []

    for q in qs:
        qid = q['question_id']
        expected = q.get('source_verses', [])
        if not expected:
            continue
            
        exp_v = expected[0]
        processed = processor.process(q['question'])
        
        # Get raw scores
        verse_details = retrieval_service.get_raw_scores(
            query=processed.normalized_query,
            transliterated_query=processed.transliterated_query,
            poet=processed.extracted_author,
            thinai=processed.extracted_thinai
        )
        
        # Candidate recall check
        # Was exp_v in ANY of the top 50 returned by dense or lexical?
        candidate_pool_hit = False
        exp_details = None
        
        for vid, details in verse_details.items():
            if details["verse_number"] == exp_v:
                exp_details = details
                if (details["dense_rank"] is not None and details["dense_rank"] <= 50) or \
                   (details["lexical_rank"] is not None and details["lexical_rank"] <= 50):
                    candidate_pool_hit = True
                break
                
        if candidate_pool_hit:
            candidate_recall_count += 1
            
        query_entry = {
            "qid": qid,
            "expected_verse": exp_v,
            "dense_rank": exp_details["dense_rank"] if exp_details else None,
            "lexical_rank": exp_details["lexical_rank"] if exp_details else None,
            "candidate_pool_hit": candidate_pool_hit,
            "experiments": {}
        }
        
        # Run through each experiment weight
        for exp_name, (d_wt, l_wt) in experiments.items():
            fused_details = apply_fusion(verse_details.copy(), d_wt, l_wt)
            
            h_rank = None
            for vid, details in fused_details.items():
                if details["verse_number"] == exp_v:
                    h_rank = details["hybrid_rank"]
                    break
                    
            query_entry["experiments"][exp_name] = {
                "hybrid_rank": h_rank,
                "hybrid_hit@1": h_rank == 1 if h_rank else False,
                "hybrid_hit@3": h_rank <= 3 if h_rank else False,
                "hybrid_hit@5": h_rank <= 5 if h_rank else False,
                "hybrid_hit@10": h_rank <= 10 if h_rank else False,
                "hybrid_hit@50": h_rank <= 50 if h_rank else False
            }
            
            results_by_exp[exp_name].append(query_entry["experiments"][exp_name])
            
        query_data.append(query_entry)

    # Compute aggregates
    exp_metrics = {}
    for exp_name in experiments:
        exp_metrics[exp_name] = {
            "hit1": sum(1 for r in results_by_exp[exp_name] if r["hybrid_hit@1"]),
            "hit3": sum(1 for r in results_by_exp[exp_name] if r["hybrid_hit@3"]),
            "hit5": sum(1 for r in results_by_exp[exp_name] if r["hybrid_hit@5"]),
            "hit10": sum(1 for r in results_by_exp[exp_name] if r["hybrid_hit@10"]),
            "hit50": sum(1 for r in results_by_exp[exp_name] if r["hybrid_hit@50"]),
        }
        
    # Rank transitions compared to E0
    transitions = {exp: {"improved": 0, "unchanged": 0, "regressed": 0} for exp in experiments}
    for q in query_data:
        base_rank = q["experiments"]["E0"]["hybrid_rank"] or 9999
        for exp_name in experiments:
            if exp_name == "E0": continue
            curr_rank = q["experiments"][exp_name]["hybrid_rank"] or 9999
            if curr_rank < base_rank:
                transitions[exp_name]["improved"] += 1
            elif curr_rank > base_rank:
                transitions[exp_name]["regressed"] += 1
            else:
                transitions[exp_name]["unchanged"] += 1

    # Output Console Summary
    print("="*80)
    print("ENGLISH CONCEPTUAL FUSION WEIGHTS EXPERIMENT")
    print("="*80)
    print(f"Candidate Recall@50: {candidate_recall_count}/{total_qs} ({(candidate_recall_count/total_qs)*100:.1f}%)")
    print("-"*80)
    print(f"{'Exp':<4} | {'Weights (D/L)':<15} | {'H@1':<5} | {'H@3':<5} | {'H@5':<5} | {'H@10':<5} | {'H@50':<5}")
    print("-"*80)
    
    for exp_name, (d_wt, l_wt) in experiments.items():
        m = exp_metrics[exp_name]
        print(f"{exp_name:<4} | {d_wt:.2f} / {l_wt:.2f}     | {m['hit1']:<5} | {m['hit3']:<5} | {m['hit5']:<5} | {m['hit10']:<5} | {m['hit50']:<5}")
        
    print("-"*80)
    print("Rank Transitions (vs E0):")
    for exp_name in experiments:
        if exp_name == "E0": continue
        t = transitions[exp_name]
        print(f"{exp_name:<4}: Improved {t['improved']:<2} | Unchanged {t['unchanged']:<2} | Regressed {t['regressed']:<2}")

    # Best H@50 config
    best_exp = max(experiments.keys(), key=lambda x: (exp_metrics[x]['hit50'], exp_metrics[x]['hit1']))
    print(f"\nBest configuration based on H@50: {best_exp}")
    
    # Generate JSON report
    report_json = {
        "candidate_recall_50": candidate_recall_count,
        "total_queries": total_qs,
        "metrics": exp_metrics,
        "transitions": transitions,
        "queries": query_data
    }
    
    reports_dir = BACKEND_DIR / "reports"
    reports_dir.mkdir(exist_ok=True)
    with open(reports_dir / "english_fusion_weights.json", "w", encoding="utf-8") as f:
        json.dump(report_json, f, indent=2)
        
    # Generate Markdown report
    md_lines = [
        "# English Conceptual Fusion Weights Experiment",
        "",
        f"**Total Queries Evaluated:** {total_qs}",
        f"**Candidate Recall@50:** {candidate_recall_count}/{total_qs} ({(candidate_recall_count/total_qs)*100:.1f}%)",
        "",
        "## Experiment Configurations",
        "| Experiment | Dense Wt | Lexical Wt | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Hit@50 |",
        "|------------|----------|------------|-------|-------|-------|--------|--------|"
    ]
    
    for exp_name, (d_wt, l_wt) in experiments.items():
        m = exp_metrics[exp_name]
        md_lines.append(f"| {exp_name} | {d_wt:.2f} | {l_wt:.2f} | {m['hit1']} | {m['hit3']} | {m['hit5']} | {m['hit10']} | {m['hit50']} |")
        
    md_lines.extend([
        "",
        "## Rank Transitions (vs E0)",
        "| Experiment | Improved | Unchanged | Regressed |",
        "|------------|----------|-----------|-----------|"
    ])
    
    for exp_name in experiments:
        if exp_name == "E0": continue
        t = transitions[exp_name]
        md_lines.append(f"| {exp_name} | {t['improved']} | {t['unchanged']} | {t['regressed']} |")
        
    md_lines.extend([
        "",
        "## Detailed Query Breakdown (E0 vs Best)",
        f"Comparing E0 (0.85/0.15) vs Best H@50 ({best_exp})",
        "",
        "| QID | Exp Verse | Candidate Pool Hit? | E0 Rank | Best Rank | Change |",
        "|-----|-----------|---------------------|---------|-----------|--------|"
    ])
    
    for q in query_data:
        e0_rank = q['experiments']['E0']['hybrid_rank'] or "Miss"
        best_rank = q['experiments'][best_exp]['hybrid_rank'] or "Miss"
        change = "Unchanged"
        if isinstance(e0_rank, int) and isinstance(best_rank, int):
            if best_rank < e0_rank: change = "Improved"
            elif best_rank > e0_rank: change = "Regressed"
        elif e0_rank == "Miss" and isinstance(best_rank, int): change = "Improved"
        elif isinstance(e0_rank, int) and best_rank == "Miss": change = "Regressed"
        
        pool_hit = "Yes" if q['candidate_pool_hit'] else "No"
        md_lines.append(f"| {q['qid']} | {q['expected_verse']} | {pool_hit} | {e0_rank} | {best_rank} | {change} |")
        
    with open(reports_dir / "english_fusion_weights.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
        
    print(f"\nSaved reports to {reports_dir}")

if __name__ == "__main__":
    main()
