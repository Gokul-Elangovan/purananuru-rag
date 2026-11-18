"""Quick retrieval quality test for Purananuru RAG."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.database import SessionLocal
from app.rag.query_processing import QueryProcessor
from app.rag.hybrid_retrieval import HybridRetrievalService
from app.rag.embedding import EmbeddingService
from app.rag.reranker import RerankerService

# Load models once
embedding_svc = EmbeddingService()
reranker_svc = RerankerService()
processor = QueryProcessor()

TEST_CASES = [
    # (query, expected_verse_number_or_None, should_find_result, description)
    ("What does Purananuru say about universal brotherhood?", 192, True, "English - famous yaadhum oore verse"),
    ("யாதும் ஊரே யாவரும் கேளிர்", 192, True, "Tamil exact - yaadhum oore"),
    ("Avvaiyar verses about generosity", None, True, "English - Avvaiyar poet filter"),
    ("kapilar poems", None, True, "Thanglish poet name"),
    ("war and valor in sangam poetry", None, True, "English - war theme"),
    # Garbage queries - should return empty or low score
    ("asdfghjkl qwerty random", None, False, "Garbage - random letters"),
    ("hello world test 123", None, False, "Garbage - non-Purananuru English"),
    ("xyz abc def", None, False, "Garbage - meaningless"),
]

def run_query(query: str):
    db = SessionLocal()
    try:
        processed = processor.process(query)
        effective = processed.transliterated_query or processed.normalized_query
        retrieval = HybridRetrievalService(db, embedding_svc, reranker_svc)
        results = retrieval.search(effective, script_type=processed.script, top_k=3,
                                   poet=processed.extracted_author, thinai=processed.extracted_thinai)
        return results
    except ValueError as e:
        return []
    finally:
        db.close()

passed = 0
failed = 0
for query, expected_verse, should_find, desc in TEST_CASES:
    results = run_query(query)
    has_results = len(results) > 0
    top_score = results[0].get('hybrid_score', 0) if results else 0
    top_verse = results[0].get('verse_number') if results else None
    
    if should_find and has_results and top_score > 0.1:
        status = "PASS"
        passed += 1
        if expected_verse and top_verse != expected_verse:
            status = f"PASS (but expected verse {expected_verse}, got {top_verse})"
    elif not should_find and (not has_results or top_score < 0.1):
        status = "PASS (correctly rejected)"
        passed += 1
    else:
        status = f"FAIL (has_results={has_results}, top_score={top_score:.3f}, verse={top_verse})"
        failed += 1
    
    print(f"{status} | {desc}")
    print(f"   Query: {query[:60]}")
    if results:
        print(f"   Top: Verse {top_verse} | score={top_score:.4f} | title={results[0].get('title','')[:40]}")
    print()

print(f"Results: {passed}/{len(TEST_CASES)} passed, {failed} failed")
