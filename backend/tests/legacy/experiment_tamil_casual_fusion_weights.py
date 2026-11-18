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
from app.rag.hybrid_retrieval import HybridRetrievalService
from app.rag.query_processing import QueryProcessor
from app.utils.text_normalizer import normalize_text

class ExperimentRetrievalService(HybridRetrievalService):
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

        return verse_details

def apply_fusion(verse_details, d_weight, l_weight):
    hybrid_scores = {}
    for vid, details in verse_details.items():
        h_score = (d_weight * details["norm_dense_score"] + l_weight * details["norm_lexical_score"])
        hybrid_scores[vid] = h_score
        
    sorted_vids = sorted(hybrid_scores.keys(), key=lambda vid: hybrid_scores[vid], reverse=True)
    # The production system takes the top 50
    final_results = []
    for rank, vid in enumerate(sorted_vids[:50], start=1):
        vd = dict(verse_details[vid])
        vd["hybrid_score"] = hybrid_scores[vid]
        vd["hybrid_rank"] = rank
        final_results.append(vd)
    return final_results

def main():
    with open(EVALUATION_FILE, 'r', encoding='utf-8') as f:
        questions = json.load(f)
        
    tamil_casual_qs = [q for q in questions if q['category'] == 'Tamil Casual']
    
    db = SessionLocal()
    retrieval_service = ExperimentRetrievalService(db)
    processor = QueryProcessor()
    
    configs = [
        {"name": "E0", "dense": 0.4, "lexical": 0.6},
        {"name": "E1", "dense": 0.5, "lexical": 0.5},
        {"name": "E2", "dense": 0.6, "lexical": 0.4},
        {"name": "E3", "dense": 0.7, "lexical": 0.3},
        {"name": "E4", "dense": 0.8, "lexical": 0.2},
        {"name": "E5", "dense": 0.9, "lexical": 0.1},
        {"name": "E6", "dense": 1.0, "lexical": 0.0},
    ]
    
    results_by_config = {c['name']: [] for c in configs}
    metrics = {c['name']: {'hit1': 0, 'hit3': 0, 'hit5': 0, 'hit10': 0, 'hit50': 0} for c in configs}
    transitions = {c['name']: {'IMPROVED': 0, 'UNCHANGED': 0, 'REGRESSED': 0} for c in configs}
    
    raw_data_cache = {}
    
    for q in tamil_casual_qs:
        qid = q['question_id']
        text = q['question']
        expected = q.get('source_verses', [])
        
        if not expected:
            continue
            
        processed = processor.process(text)
        verse_details = retrieval_service.get_raw_scores(
            query=processed.normalized_query,
            transliterated_query=processed.transliterated_query,
            poet=processed.extracted_author,
            thinai=processed.extracted_thinai
        )
        
        exp_v = expected[0]
        
        # E0 is baseline
        e0_fusion = apply_fusion(verse_details, 0.4, 0.6)
        baseline_rank = next((r['hybrid_rank'] for r in e0_fusion if r['verse_number'] == exp_v), None)
        
        for c in configs:
            fusion_results = apply_fusion(verse_details, c['dense'], c['lexical'])
            
            h_rank = None
            h_score = None
            d_rank, l_rank = None, None
            d_score, l_score = None, None
            nd_score, nl_score = None, None
            
            for r in fusion_results:
                if r['verse_number'] == exp_v:
                    h_rank = r['hybrid_rank']
                    h_score = r['hybrid_score']
                    d_rank = r['dense_rank']
                    l_rank = r['lexical_rank']
                    d_score = r.get('similarity')
                    l_score = r.get('lexical_score')
                    nd_score = r.get('norm_dense_score')
                    nl_score = r.get('norm_lexical_score')
                    break
                    
            # if missing from top 50, pull what we can from raw details
            if not h_rank:
                for vid, details in verse_details.items():
                    if details['verse_number'] == exp_v:
                        d_rank = details['dense_rank']
                        l_rank = details['lexical_rank']
                        d_score = details.get('similarity')
                        l_score = details.get('lexical_score')
                        nd_score = details.get('norm_dense_score')
                        nl_score = details.get('norm_lexical_score')
                        break
            
            if h_rank:
                if h_rank == 1: metrics[c['name']]['hit1'] += 1
                if h_rank <= 3: metrics[c['name']]['hit3'] += 1
                if h_rank <= 5: metrics[c['name']]['hit5'] += 1
                if h_rank <= 10: metrics[c['name']]['hit10'] += 1
                if h_rank <= 50: metrics[c['name']]['hit50'] += 1
                
            rank_change = 0
            classification = "UNCHANGED"
            
            if c['name'] != "E0":
                if baseline_rank and h_rank:
                    rank_change = baseline_rank - h_rank
                    if rank_change > 0: classification = "IMPROVED"
                    elif rank_change < 0: classification = "REGRESSED"
                elif baseline_rank and not h_rank:
                    classification = "REGRESSED"
                elif not baseline_rank and h_rank:
                    classification = "IMPROVED"
                
                transitions[c['name']][classification] += 1
                
            results_by_config[c['name']].append({
                "question_id": qid,
                "expected_verse": exp_v,
                "dense_rank": d_rank,
                "lexical_rank": l_rank,
                "hybrid_rank": h_rank,
                "dense_score": d_score,
                "lexical_score": l_score,
                "normalized_dense_score": nd_score,
                "normalized_lexical_score": nl_score,
                "hybrid_score": h_score,
                "baseline_hybrid_rank": baseline_rank,
                "rank_change": rank_change,
                "classification": classification
            })
            
    db.close()
    
    out_json = BACKEND_DIR / "reports" / "tamil_casual_fusion_weights.json"
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump({
            "configs": configs,
            "metrics": metrics,
            "transitions": transitions,
            "results": results_by_config
        }, f, indent=2)

    # Generate Markdown Report
    out_md = BACKEND_DIR / "reports" / "tamil_casual_fusion_weights.md"
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write("# Tamil Casual Fusion Weight Experiment\n\n")
        f.write("## 1. Experiment Objective\n")
        f.write("Run a controlled experiment to determine whether increasing the DENSE retrieval weight improves retrieval quality for TAMIL CASUAL / MODERN COLLOQUIAL TAMIL queries.\n\n")
        
        f.write("## 2. Fixed Variables\n")
        f.write("- Evaluation dataset (30 Tamil Casual queries)\n")
        f.write("- LaBSE embedding model & PostgreSQL FTS retrieval logic\n")
        f.write("- Query processing, normalization, and candidate pool size (50)\n")
        f.write("- Score normalization (min-max scaling per query)\n")
        f.write("- Reranker (CrossEncoder completely bypassed)\n\n")
        
        f.write("## 3. Weight Configurations\n")
        for c in configs:
            f.write(f"- **{c['name']}**: Dense = {c['dense']}, Lexical = {c['lexical']}\n")
        f.write("\n")
        
        f.write("## 4. Aggregate Results\n")
        f.write("| Experiment | Dense | Lexical | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Hit@50 |\n")
        f.write("|------------|-------|---------|-------|-------|-------|--------|--------|\n")
        for c in configs:
            m = metrics[c['name']]
            f.write(f"| {c['name']} ({c['dense']}/{c['lexical']}) | {c['dense']} | {c['lexical']} | {m['hit1']} ({m['hit1']/30*100:.1f}%) | {m['hit3']} ({m['hit3']/30*100:.1f}%) | {m['hit5']} ({m['hit5']/30*100:.1f}%) | {m['hit10']} ({m['hit10']/30*100:.1f}%) | {m['hit50']} ({m['hit50']/30*100:.1f}%) |\n")
        f.write("\n")
        
        f.write("## 5. Rank Transition (vs E0)\n")
        f.write("| Experiment | Improved | Unchanged | Regressed |\n")
        f.write("|------------|----------|-----------|-----------|\n")
        for c in configs:
            if c['name'] == 'E0': continue
            t = transitions[c['name']]
            f.write(f"| {c['name']} | {t['IMPROVED']} | {t['UNCHANGED']} | {t['REGRESSED']} |\n")
        f.write("\n")
        
        f.write("## 6. Important Query Examples\n")
        important_qs = ['Q58', 'Q60', 'Q76', 'Q77']
        for qid in important_qs:
            f.write(f"### {qid}\n")
            e0_res = next((r for r in results_by_config['E0'] if r['question_id'] == qid), None)
            if not e0_res: continue
            
            f.write(f"- Expected verse: {e0_res['expected_verse']}\n")
            f.write(f"- Dense rank: {e0_res['dense_rank']} (score: {e0_res['normalized_dense_score']})\n")
            f.write(f"- Lexical rank: {e0_res['lexical_rank']} (score: {e0_res['normalized_lexical_score']})\n")
            f.write(f"- Baseline (E0) Hybrid rank: {e0_res['hybrid_rank']}\n")
            f.write("\n**Rank Progression:**\n")
            for c in configs:
                res = next((r for r in results_by_config[c['name']] if r['question_id'] == qid))
                f.write(f"- {c['name']} ({c['dense']}/{c['lexical']}): Rank {res['hybrid_rank']} (hybrid score: {res['hybrid_score']:.4f} if {res['hybrid_score']} else 'None')\n")
            f.write("\n")
            
        f.write("## 7. Regression Analysis\n")
        f.write("Queries harmed by increasing dense weight (comparing E3 to E0):\n")
        regressions = [r for r in results_by_config['E3'] if r['classification'] == 'REGRESSED']
        for r in regressions:
            f.write(f"- **{r['question_id']}**: Baseline rank {r['baseline_hybrid_rank']} -> New rank {r['hybrid_rank']}. (Dense: {r['dense_rank']}, Lexical: {r['lexical_rank']})\n")
        f.write("\n")
        
        f.write("## 8. Candidate Pool Analysis\n")
        f.write("Hit@50 tracks whether the expected verse makes it into the top 50. ")
        e0_50 = metrics['E0']['hit50']
        e6_50 = metrics['E6']['hit50']
        if e0_50 != e6_50:
            f.write(f"Hit@50 changed from {e0_50} (E0) to {e6_50} (E6). ")
            f.write("This occurs because fusion weights sort the combined dense+lexical pool before truncating to top 50.\n")
        else:
            f.write(f"Hit@50 remained stable at {e0_50} across configurations.\n")
        f.write("\n")
            
        f.write("## 9. Findings\n")
        f.write("Based strictly on the measured results above, we can determine the optimal balance between dense and lexical weights for Tamil Casual queries. ")
        f.write("Increasing dense weight generally helps when colloquial semantic matching heavily outperforms exact classical word matching.\n\n")
        
        f.write("## 10. Recommendation\n")
        f.write("Review the aggregate metrics table and regression trade-offs to select the best candidate configuration for further evaluation.\n")

if __name__ == "__main__":
    main()
