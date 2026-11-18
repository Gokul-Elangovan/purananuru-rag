"""
====================================================================================================
PURANANURU RAG - SMOKE TEST: API ENDPOINTS
====================================================================================================

PURPOSE:
    Smoke test script verifying POST /api/query REST endpoint responses for Tamil, Thanglish, and English inputs.

EXECUTION ROLE:
    [Automated Test Module] - API smoke test script.
====================================================================================================
"""

import json
import sys
from pathlib import Path

_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from app.main import app



def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    client = TestClient(app)

    queries = [
        "யாதும் ஊரே",
        "yaadhum oorey",
        "What does Purananuru say about universal brotherhood?",
    ]

    print("=" * 80)
    print("QUERY API V1 - MANUAL SMOKE TEST")
    print("=" * 80)

    for query in queries:
        print(f"\nSending Query: '{query}'")
        print("-" * 50)
        response = client.post("/api/query", json={"query": query})
        print(f"HTTP Status: {response.status_code}")

        if response.status_code == 200:
            data = response.json()
            print("Query Processing info:", json.dumps(data["query"], ensure_ascii=False))
            print("Retrieval info:", data["retrieval"])
            print(f"Results Count: {len(data['results'])}")
            if data["results"]:
                top = data["results"][0]
                print(f"Top Result: Verse {top['verse_number']} | Title: {top['title']} | Hybrid Score: {top['hybrid_score']:.4f}")
        else:
            print("Error Response:", response.text)

    print("\n" + "=" * 80)
    print("SMOKE TEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
