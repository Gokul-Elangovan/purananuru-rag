import json
import sys
from pathlib import Path
import time

from dotenv import load_dotenv
load_dotenv()

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database import SessionLocal
from app.rag.hybrid_retrieval import HybridRetrievalService
from app.rag.query_processing import QueryProcessor
from app.rag.reranker import RerankerService

EVALUATION_FILE = BACKEND_DIR.parent / "data" / "evaluation_questions.json"
REPORT_FILE = BACKEND_DIR / "reports" / "hybrid_retrieval_evaluation_report.json"
OUTPUT_FILE = BACKEND_DIR / "retrieval_failure_analysis.json"

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if not EVALUATION_FILE.exists():
        print(f"File not found: {EVALUATION_FILE}")
        return

    with EVALUATION_FILE.open("r", encoding="utf-8") as f:
        questions = json.load(f)

    existing_report = {}
    if REPORT_FILE.exists():
        with REPORT_FILE.open("r", encoding="utf-8") as f:
            existing_report = json.load(f)
    else:
        print(f"Warning: {REPORT_FILE} not found. Reranker ranks will be empty.")

    db = SessionLocal()
    processor = QueryProcessor()
    retrieval_service = HybridRetrievalService(db)
    reranker_service = RerankerService()

    report = {
        "questions": [],
        "summaries": {
            "tamil": {"total": 0, "dense_recall": 0, "lexical_recall": 0, "hybrid_recall": 0, "r1": 0, "r5": 0, "failures": {"retrieval": 0, "ranking": 0, "query_processing": 0}},
            "latin": {"total": 0, "dense_recall": 0, "lexical_recall": 0, "hybrid_recall": 0, "r1": 0, "r5": 0, "failures": {"retrieval": 0, "ranking": 0, "query_processing": 0}},
            "mixed": {"total": 0, "dense_recall": 0, "lexical_recall": 0, "hybrid_recall": 0, "r1": 0, "r5": 0, "failures": {"retrieval": 0, "ranking": 0, "query_processing": 0}},
        }
    }

    try:
        for idx, item in enumerate(questions):
            expected_verses = item.get("source_verses", [])
            if not expected_verses:
                continue

            q_id = item["question_id"]
            cat = item["category"]
            query = item["question"]

            print(f"[{idx+1}/{len(questions)}] Processing {q_id}")

            processed = processor.process(query)

            # Step 1: Query Processing
            norm_q = processed.normalized_query
            script = processed.script
            is_thanglish = processed.is_thanglish
            trans_q = processed.transliterated_query
            poet = processed.extracted_author
            thinai = processed.extracted_thinai

            # Step 2: Dense Retrieval (Dual Dense logic matched from hybrid_retrieval)
            dense_res_1 = retrieval_service.dense_search(norm_q, limit=50, poet=poet, thinai=thinai)
            if trans_q and trans_q != norm_q:
                dense_res_2 = retrieval_service.dense_search(trans_q, limit=50, poet=poet, thinai=thinai)
                d_dict = {r["verse_id"]: r for r in dense_res_1}
                for r in dense_res_2:
                    vid = r["verse_id"]
                    if vid not in d_dict or r["similarity"] > d_dict[vid]["similarity"]:
                        d_dict[vid] = r
                dense_res_1 = list(d_dict.values())

            dense_res = sorted(dense_res_1, key=lambda x: x["similarity"], reverse=True)[:50]
            dense_ranks = {r["verse_number"]: i+1 for i, r in enumerate(dense_res)}
            dense_scores = {r["verse_number"]: r["similarity"] for r in dense_res}

            # Step 3: Lexical Retrieval
            lex_q = trans_q if trans_q else norm_q
            lex_res = retrieval_service.lexical_search(lex_q, limit=50, poet=poet, thinai=thinai)
            lex_ranks = {r["verse_number"]: i+1 for i, r in enumerate(lex_res)}
            lex_scores = {r["verse_number"]: r["lexical_score"] for r in lex_res}

            # Step 4: Hybrid Retrieval
            old_reranker = getattr(retrieval_service, 'reranker_service', None)
            if hasattr(retrieval_service, 'reranker_service'):
                delattr(retrieval_service, 'reranker_service')

            hybrid_res = retrieval_service.search(
                query=norm_q,
                transliterated_query=trans_q,
                script_type=script,
                top_k=50,
                dense_candidates=50,
                keyword_candidates=50,
                poet=poet,
                thinai=thinai
            )

            if old_reranker:
                retrieval_service.reranker_service = old_reranker

            hybrid_ranks = {r["verse_number"]: i+1 for i, r in enumerate(hybrid_res)}

            # Step 5: Reranking (Pulled from existing report to save API calls)
            # Find the question in the existing report
            existing_q = next((q for q in existing_report.get("questions", []) if q["question_id"] == q_id), None)

            rerank_ranks = {}
            if existing_q and "retrieved_verses" in existing_q:
                # retrieved_verses is a list of verse_numbers in ranked order
                for i, v_num in enumerate(existing_q["retrieved_verses"]):
                    rerank_ranks[v_num] = i + 1

            # Analysis for each expected verse
            for ev in expected_verses:
                d_rank = dense_ranks.get(ev)
                l_rank = lex_ranks.get(ev)
                h_rank = hybrid_ranks.get(ev)
                r_rank = rerank_ranks.get(ev)

                classification = []
                if r_rank and r_rank <= 5:
                    classification.append("SUCCESS")
                else:
                    if not h_rank or h_rank > 30:
                        classification.append("RETRIEVAL_FAILURE")
                        if not d_rank: classification.append("DENSE_FAILURE")
                        if not l_rank: classification.append("LEXICAL_FAILURE")
                    else:
                        classification.append("RANKING_FAILURE")
                        if r_rank and r_rank > 5:
                            classification.append("RERANKING_FAILURE")

                    if cat == "Thinai-specific" and not thinai:
                        classification.append("QUERY_PROCESSING_FAILURE")
                    if is_thanglish and not trans_q:
                        classification.append("QUERY_PROCESSING_FAILURE")

                report["questions"].append({
                    "question_id": q_id,
                    "category": cat,
                    "query": query,
                    "expected_verse": ev,
                    "normalized_query": norm_q,
                    "script": script,
                    "is_thanglish": is_thanglish,
                    "dense_rank": d_rank,
                    "lexical_rank": l_rank,
                    "hybrid_rank": h_rank,
                    "reranker_rank": r_rank,
                    "classifications": classification
                })

                # Summaries
                s_type = "latin" if is_thanglish else script
                if s_type not in report["summaries"]: s_type = "latin"

                s = report["summaries"][s_type]
                s["total"] += 1
                if d_rank: s["dense_recall"] += 1
                if l_rank: s["lexical_recall"] += 1
                if h_rank and h_rank <= 30: s["hybrid_recall"] += 1
                if r_rank and r_rank == 1: s["r1"] += 1
                if r_rank and r_rank <= 5: s["r5"] += 1

                if "RETRIEVAL_FAILURE" in classification: s["failures"]["retrieval"] += 1
                if "RANKING_FAILURE" in classification: s["failures"]["ranking"] += 1
                if "QUERY_PROCESSING_FAILURE" in classification: s["failures"]["query_processing"] += 1

    finally:
        db.close()

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "="*50)
    print("THREE-LANGUAGE SUMMARY")
    print("="*50)
    for lang in ["tamil", "latin", "mixed"]:
        s = report["summaries"][lang]
        if s["total"] == 0: continue
        print(f"--- {lang.upper()} ---")
        print(f"Total Expected Verses: {s['total']}")
        print(f"Dense Recall: {s['dense_recall']}/{s['total']} ({(s['dense_recall']/s['total']*100):.1f}%)")
        print(f"Lexical Recall: {s['lexical_recall']}/{s['total']} ({(s['lexical_recall']/s['total']*100):.1f}%)")
        print(f"Hybrid Recall: {s['hybrid_recall']}/{s['total']} ({(s['hybrid_recall']/s['total']*100):.1f}%)")
        print(f"Reranked R@1: {s['r1']}/{s['total']} ({(s['r1']/s['total']*100):.1f}%)")
        print(f"Reranked R@5: {s['r5']}/{s['total']} ({(s['r5']/s['total']*100):.1f}%)")
        print(f"Retrieval Failures: {s['failures']['retrieval']}")
        print(f"Ranking Failures: {s['failures']['ranking']}")
        print(f"Query Proc Failures: {s['failures']['query_processing']}")
        print()

if __name__ == "__main__":
    main()
