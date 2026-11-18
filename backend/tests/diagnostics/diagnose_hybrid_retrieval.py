"""
====================================================================================================
PURANANURU RAG - HYBRID RETRIEVAL DIAGNOSTICS PROFILER
====================================================================================================

PURPOSE:
    Performs deep diagnostic profiling on candidate selection, score distribution, and rank fusion
    across representative Tamil, Thanglish, and English query categories.

EXECUTION ROLE:
    [Evaluation & Benchmark Script] - Retrieval fusion diagnostics and rank analysis tool.

TECHNIQUES & ALGORITHMS:
    - Side-by-Side Rank Inspection: Compares Dense Top-10 vs Lexical Top-10 vs Hybrid RRF Top-10.
    - Candidate Overlap Diagnostics: Measures verses unique to lexical search and dense search.

HOW IT WORKS:
    1. Executes 5 representative diagnostic queries (Tamil, English, Terminology, Thinai, Thanglish).
    2. Runs Dense, Lexical, and Hybrid retrieval methods separately.
    3. Prints top 10 candidate lists and expected verse rank positions.
    4. Displays candidate overlap statistics to assess fusion efficacy.

LOGGING & ERROR TRACING:
    Logs diagnostic findings and rank metrics to stdout.
====================================================================================================
"""

import json
import sys
from pathlib import Path

_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent
EVALUATION_FILE = PROJECT_ROOT / "data" / "evaluation_questions.json"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


from app.database import SessionLocal
from app.rag.hybrid_retrieval import HybridRetrievalService


DIAGNOSTIC_QUERIES = [
    {
        "label": "1. Tamil Query",
        "query": "யாதும் ஊரே யாவரும் கேளிர்",
        "expected": [192],
    },
    {
        "label": "2. English Conceptual Query",
        "query": "All places are my town and everyone is my relative",
        "expected": [192],
    },
    {
        "label": "3. Exact/Literary Terminology Query",
        "query": "முத்தீ",
        "expected": [2],
    },
    {
        "label": "4. Thinai-specific Query (Q23)",
        "query": "வெட்சி திணை வெட்சிப் பூ",
        "expected": [286],
    },
    {
        "label": "5. Thanglish Query (Q11)",
        "query": "Purananuru verse 192 padal yaadhum oorey",
        "expected": [192],
    },
]


def diagnose() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 80)
    print("HYBRID RETRIEVAL DIAGNOSTIC REPORT")
    print("=" * 80)

    db = SessionLocal()

    try:
        service = HybridRetrievalService(db)

        for q_info in DIAGNOSTIC_QUERIES:
            label = q_info["label"]
            query = q_info["query"]
            expected = q_info["expected"]

            print("\n" + "=" * 80)
            print(f"QUERY: {label}")
            print(f"Text    : '{query}'")
            print(f"Expected: {expected}")
            print("=" * 80)

            dense_res = service.dense_search(query, limit=50)
            lexical_res = service.lexical_search(query, limit=50)
            hybrid_res = service.search(query, top_k=50)

            dense_top10 = dense_res[:10]
            lexical_top10 = lexical_res[:10]
            hybrid_top10 = hybrid_res[:10]

            dense_ids_50 = {r["verse_number"] for r in dense_res}
            lexical_ids_50 = {r["verse_number"] for r in lexical_res}
            hybrid_ids_50 = {r["verse_number"] for r in hybrid_res}

            unique_to_lexical = lexical_ids_50 - dense_ids_50

            print("\n1. DENSE TOP 10:")
            if dense_top10:
                for r in dense_top10:
                    print(f"   Verse {r['verse_number']:>3} | Similarity: {r['similarity']:.4f} | Title: {r['title'][:40]}")
            else:
                print("   None")

            print("\n2. LEXICAL TOP 10 (PostgreSQL TSVECTOR):")
            if lexical_top10:
                for r in lexical_top10:
                    print(f"   Verse {r['verse_number']:>3} | TS_Rank: {r['lexical_score']:.4f} | Title: {r['title'][:40]}")
            else:
                print("   None (0 matches returned by PostgreSQL tsvector websearch)")

            print("\n3. FINAL HYBRID TOP 10:")
            if hybrid_top10:
                for r in hybrid_top10:
                    d_rank = f"DenseRank:{r['dense_rank']}" if r.get("dense_rank") else "Dense:None"
                    l_rank = f"LexicalRank:{r['lexical_rank']}" if r.get("lexical_rank") else "Lexical:None"
                    print(f"   Verse {r['verse_number']:>3} | HybridScore: {r['hybrid_score']:.4f} | {d_rank} | {l_rank}")
            else:
                print("   None")

            print("\n4. CANDIDATE & MATCH DIAGNOSTICS:")
            print(f"   - Total Lexical Matches Found  : {len(lexical_res)}")
            print(f"   - Verses Unique to Lexical     : {sorted(list(unique_to_lexical))[:10]}{'...' if len(unique_to_lexical) > 10 else ''} (Total: {len(unique_to_lexical)})")

            for exp_v in expected:
                in_dense = exp_v in dense_ids_50
                dense_pos = next((i + 1 for i, r in enumerate(dense_res) if r["verse_number"] == exp_v), "Not in Top 50")

                in_lexical = exp_v in lexical_ids_50
                lexical_pos = next((i + 1 for i, r in enumerate(lexical_res) if r["verse_number"] == exp_v), "Not in Top 50")

                in_hybrid = exp_v in hybrid_ids_50
                hybrid_pos = next((i + 1 for i, r in enumerate(hybrid_res) if r["verse_number"] == exp_v), "Not in Top 50")

                print(f"\n   Expected Verse {exp_v}:")
                print(f"     - Present in Dense Top 50?   : {in_dense} (Rank: {dense_pos})")
                print(f"     - Present in Lexical Top 50? : {in_lexical} (Rank: {lexical_pos})")
                print(f"     - Present in Hybrid Top 50?  : {in_hybrid} (Rank: {hybrid_pos})")

    finally:
        db.close()


if __name__ == "__main__":
    diagnose()
