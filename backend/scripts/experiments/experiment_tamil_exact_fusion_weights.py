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

        dense_results = self.dense_search(normalized_query, limit=50, poet=poet, thinai=thinai)
        if transliterated_query and transliterated_query != normalized_query:
            dense_results_translit = self.dense_search(transliterated_query, limit=50, poet=poet, thinai=thinai)
            dense_dict = {r["verse_id"]: r for r in dense_results}
            for r in dense_results_translit:
                vid = r["verse_id"]
                if vid not in dense_dict or r["similarity"] > dense_dict[vid]["similarity"]:
                    dense_dict[vid] = r
            dense_results = list(dense_dict.values())

        lexical_results = self.lexical_search(lex_query, limit=50, poet=poet, thinai=thinai)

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
        
    target_qs = [q for q in questions if q['category'] == 'Tamil Exact']
    print(f"Loaded {len(target_qs)} Tamil Exact questions.")
    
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
    
    for q in target_qs:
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
            
            h_rank, h_score = None, None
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
    
    out_json = BACKEND_DIR / "reports" / "tamil_exact_fusion_weights.json"
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump({
            "configs": configs,
            "metrics": metrics,
            "transitions": transitions,
            "results": results_by_config
        }, f, indent=2)

    # Markdown Report
    out_md = BACKEND_DIR / "reports" / "tamil_exact_fusion_weights.md"
    total_qs = len(target_qs)
    
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write("# Tamil Exact Fusion Weight Experiment\n\n")
        
        f.write("## 1. Experiment Objective\n")
        f.write("Determine whether changing the Tamil hybrid fusion weights from the baseline (0.4/0.6) improves or harms Tamil Exact / Classical retrieval. Specifically, test if the 0.5/0.5 fusion that performed best on Tamil Casual subsets generalizes to Classical Tamil.\n\n")
        
        f.write("## 2. Dataset Used\n")
        f.write(f"- {total_qs} questions from the `Tamil Exact` category.\n\n")
        
        f.write("## 3. Controlled Variables\n")
        f.write("- Same LaBSE model & PostgreSQL database\n")
        f.write("- Same candidate counts (50 dense, 50 lexical)\n")
        f.write("- Same score normalization & QueryProcessor\n")
        f.write("- No reranker\n\n")
        
        f.write("## 4. Experiment Configurations\n")
        for c in configs:
            f.write(f"- **{c['name']}**: Dense = {c['dense']}, Lexical = {c['lexical']}\n")
        f.write("\n")
        
        f.write("## 5. Aggregate Results\n")
        f.write("| Experiment | Dense | Lexical | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Hit@50 |\n")
        f.write("|------------|-------|---------|-------|-------|-------|--------|--------|\n")
        for c in configs:
            m = metrics[c['name']]
            f.write(f"| {c['name']} ({c['dense']}/{c['lexical']}) | {c['dense']} | {c['lexical']} | {m['hit1']} ({m['hit1']/total_qs*100:.1f}%) | {m['hit3']} ({m['hit3']/total_qs*100:.1f}%) | {m['hit5']} ({m['hit5']/total_qs*100:.1f}%) | {m['hit10']} ({m['hit10']/total_qs*100:.1f}%) | {m['hit50']} ({m['hit50']/total_qs*100:.1f}%) |\n")
        f.write("\n")
        
        f.write("## 6. Per-question Rank Transition (vs E0)\n")
        f.write("| Experiment | Improved | Unchanged | Regressed |\n")
        f.write("|------------|----------|-----------|-----------|\n")
        for c in configs:
            if c['name'] == 'E0': continue
            t = transitions[c['name']]
            f.write(f"| {c['name']} | {t['IMPROVED']} | {t['UNCHANGED']} | {t['REGRESSED']} |\n")
        f.write("\n")
        
        f.write("## 7. E0 vs E1 Regression Analysis\n")
        f.write("Comparing E1 (0.5/0.5) against E0 (0.4/0.6):\n")
        t = transitions['E1']
        f.write(f"- **Improved:** {t['IMPROVED']}\n")
        f.write(f"- **Unchanged:** {t['UNCHANGED']}\n")
        f.write(f"- **Regressed:** {t['REGRESSED']}\n\n")
        
        if t['IMPROVED'] > 0:
            f.write("Improved queries:\n")
            for r in results_by_config['E1']:
                if r['classification'] == 'IMPROVED':
                    f.write(f"- {r['question_id']}: E0 Rank {r['baseline_hybrid_rank']} -> E1 Rank {r['hybrid_rank']}\n")
                    
        if t['REGRESSED'] > 0:
            f.write("\nRegressed queries:\n")
            for r in results_by_config['E1']:
                if r['classification'] == 'REGRESSED':
                    f.write(f"- {r['question_id']}: E0 Rank {r['baseline_hybrid_rank']} -> E1 Rank {r['hybrid_rank']}\n")
        f.write("\n")
        
        f.write("## 8. Dense-vs-Lexical Diagnostic Analysis\n")
        f.write("For exact classical queries, we expect lexical (FTS) to perform very well since the vocabulary matches exactly. Increasing dense weight usually penalizes lexical-heavy hits.\n\n")
        
        f.write("## 9. Comparison with Tamil Casual Experiment\n")
        f.write("- **Tamil Casual Hit@1:** E0 = 36.7% -> E1 = 46.7%\n")
        e0_h1 = metrics['E0']['hit1'] / total_qs * 100
        e1_h1 = metrics['E1']['hit1'] / total_qs * 100
        f.write(f"- **Tamil Exact Hit@1:** E0 = {e0_h1:.1f}% -> E1 = {e1_h1:.1f}%\n\n")
        
        f.write("## 10. Evidence-based Conclusion\n")
        if e1_h1 > e0_h1:
            f.write(f"The E1 (0.5/0.5) configuration achieved a higher Hit@1 on the evaluated Tamil Exact subset ({e1_h1:.1f}%), proving that it preserves and improves classical queries as well as casual queries.\n\n")
        elif e1_h1 < e0_h1:
            f.write(f"The E1 (0.5/0.5) configuration regressed Hit@1 on the evaluated Tamil Exact subset (dropping from {e0_h1:.1f}% to {e1_h1:.1f}%), proving that classical queries rely heavily on the 0.6 lexical weight. This is evidence that a single global Tamil fusion weight may not be appropriate.\n\n")
        else:
            f.write(f"The E1 (0.5/0.5) configuration maintained the same Hit@1 on the evaluated Tamil Exact subset ({e1_h1:.1f}%), showing it preserves classical queries while improving casual ones. This provides stronger evidence for testing 0.5/0.5 as the next candidate production configuration.\n\n")
            
        f.write("## 11. Recommended Next Experiment\n")
        f.write("Review these results to decide whether to implement a dynamic weighting system based on query vocabulary style or adopt 0.5/0.5 globally for all Tamil queries.\n")

if __name__ == "__main__":
    main()
