"""
====================================================================================================
PURANANURU RAG - INTEGRATION TEST: HYBRID RETRIEVAL SEARCH
====================================================================================================

PURPOSE:
    Interactive integration test script executing HybridRetrievalService query search and displaying top candidate scores.

EXECUTION ROLE:
    [Automated Test Module] - Integration test for HybridRetrievalService.
====================================================================================================
"""

import sys
from pathlib import Path

_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database import SessionLocal
from app.rag.hybrid_retrieval import HybridRetrievalService
from app.rag.query_processing import QueryProcessor



def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if len(sys.argv) > 1:
        query_text = " ".join(sys.argv[1:])
    else:
        query_text = "யாதும் ஊரே யாவரும் கேளிர்"

    print("=" * 80)
    print("PURANANURU RAG - INTERACTIVE HYBRID SEARCH TEST")
    print("=" * 80)

    # 1. Query Processing
    processor = QueryProcessor()
    processed = processor.process(query_text)

    print(f"Original Query   : {processed.original_query}")
    print(f"Normalized Query : {processed.normalized_query}")
    print(f"Detected Script  : {processed.script}")
    print(f"Is Thanglish?    : {processed.is_thanglish}")
    print("=" * 80)

    # 2. Hybrid Search Execution
    db = SessionLocal()
    try:
        service = HybridRetrievalService(db)
        results = service.search(processed.normalized_query, top_k=5)

        print(f"\nTOP {len(results)} HYBRID RETRIEVAL RESULTS:\n")
        for rank, r in enumerate(results, start=1):
            d_rank = f"DenseRank:{r['dense_rank']}" if r.get("dense_rank") else "Dense:None"
            l_rank = f"LexicalRank:{r['lexical_rank']}" if r.get("lexical_rank") else "Lexical:None"
            print(f"#{rank} | Verse {r['verse_number']:>3} | HybridScore: {r['hybrid_score']:.4f} | {d_rank} | {l_rank}")
            print(f"   Title   : {r['title']}")
            print(f"   Thinai  : {r['thinai']} | Thurai: {r['thurai']}")
            print(f"   Tamil   : {r['text_original'][:80]}...")
            print(f"   English : {r['explanation_english'][:100]}...")
            print("-" * 80)

    finally:
        db.close()


if __name__ == "__main__":
    main()
