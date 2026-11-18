"""
====================================================================================================
PURANANURU RAG - INTEGRATION TEST: DENSE RETRIEVAL SEARCH
====================================================================================================

PURPOSE:
    Integration test script executing dense vector RetrievalService query search.

EXECUTION ROLE:
    [Automated Test Module] - Integration test for RetrievalService.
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
from app.rag.retrieval import RetrievalService



def main() -> None:
    query = input("Enter your query: ").strip()

    if not query:
        print("Query cannot be empty.")
        return

    db = SessionLocal()

    try:
        retrieval_service = RetrievalService(db)
        results = retrieval_service.search(query, top_k=5)

        print("\n" + "=" * 80)
        print(f"Query: {query}")
        print("=" * 80)

        for index, result in enumerate(results, start=1):
            print(f"\n#{index}")
            print(f"Verse Number : {result['verse_number']}")
            print(f"Title        : {result['title']}")
            print(f"Similarity   : {result['similarity']:.4f}")
            print(f"Thinai       : {result['thinai']}")
            print(f"Thurai       : {result['thurai']}")
            print(f"\nTamil:")
            print(result["text_original"])
            print(f"\nEnglish Explanation:")
            print(result["explanation_english"])

    finally:
        db.close()


if __name__ == "__main__":
    main()