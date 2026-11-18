"""
====================================================================================================
PURANANURU RAG - DENSE RETRIEVAL BASELINE EVALUATOR
====================================================================================================

PURPOSE:
    Evaluates Dense Vector Retrieval V1 performance (LaBSE/BGE-M3 + Cosine Similarity) across
    benchmark question suite (data/evaluation_questions.json). Calculates baseline Recall@1, @5, @10, @50.

EXECUTION ROLE:
    [Evaluation & Benchmark Script] - Dense vector baseline retrieval metrics tool.

TECHNIQUES & ALGORITHMS:
    - Cosine Distance Ranking: Evaluates dense embedding vector similarity performance.
    - Automated Report Export: Exports baseline metrics to backend/reports/retrieval_evaluation_report.json.

HOW IT WORKS:
    1. Loads evaluation questions (data/evaluation_questions.json).
    2. Runs RetrievalService.search() dense vector queries for each test question.
    3. Calculates Recall@1, @5, @10, and @50 metrics.
    4. Writes baseline performance report to backend/reports/.
====================================================================================================
"""

import json
import sys
from pathlib import Path
from collections import defaultdict

_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent
EVALUATION_FILE = PROJECT_ROOT / "data" / "evaluation_questions.json"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))



from app.database import SessionLocal
from app.rag.retrieval import RetrievalService


# -------------------------------------------------------------------
# Evaluation configuration
# -------------------------------------------------------------------

TOP_K_VALUES = [1, 5, 10, 50]


# -------------------------------------------------------------------
# Load evaluation questions
# -------------------------------------------------------------------

def load_questions() -> list[dict]:
    if not EVALUATION_FILE.exists():
        raise FileNotFoundError(
            f"Evaluation file not found:\n{EVALUATION_FILE}"
        )

    with EVALUATION_FILE.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list):
        raise ValueError("evaluation_questions.json must contain a JSON array.")

    return questions


# -------------------------------------------------------------------
# Check whether retrieval found an expected verse
# -------------------------------------------------------------------

def is_relevant_result(result: dict, source_verses: list[int]) -> bool:
    return result["verse_number"] in source_verses


# -------------------------------------------------------------------
# Calculate Recall@K
# -------------------------------------------------------------------

def calculate_recall(results: list[dict], source_verses: list[int], k: int) -> bool:
    top_k_results = results[:k]

    return any(
        is_relevant_result(result, source_verses)
        for result in top_k_results
    )


# -------------------------------------------------------------------
# Main evaluation
# -------------------------------------------------------------------

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    questions = load_questions()

    print("=" * 80)
    print("PURANANURU RAG - RETRIEVAL BASELINE EVALUATION")
    print("=" * 80)

    print(f"Evaluation file : {EVALUATION_FILE}")
    print(f"Total questions : {len(questions)}")
    print()

    db = SessionLocal()

    try:
        retrieval_service = RetrievalService(db)

        overall_hits = defaultdict(int)
        category_hits = defaultdict(lambda: defaultdict(int))
        category_totals = defaultdict(int)

        out_of_scope_results = []

        detailed_results = []

        for index, item in enumerate(questions, start=1):

            question_id = item["question_id"]
            category = item["category"]
            question = item["question"]
            source_verses = item.get("source_verses", [])

            print(
                f"[{index}/{len(questions)}] "
                f"{question_id} | {category}"
            )

            results = retrieval_service.search(
                question,
                top_k=50,
            )

            # -------------------------------------------------------
            # Out-of-scope question
            # -------------------------------------------------------

            if not source_verses:

                top_result = results[0] if results else None

                out_of_scope_results.append(
                    {
                        "question_id": question_id,
                        "category": category,
                        "question": question,
                        "top_result": (
                            top_result["verse_number"]
                            if top_result
                            else None
                        ),
                        "top_similarity": (
                            top_result["similarity"]
                            if top_result
                            else None
                        ),
                    }
                )

                sim_str = f"{top_result['similarity']:.4f}" if top_result else "N/A"
                verse_num_str = top_result['verse_number'] if top_result else "None"

                print(
                    "    OUT-OF-SCOPE | "
                    f"Top result: {verse_num_str} | "
                    f"Similarity: {sim_str}"
                )

                detailed_results.append(
                    {
                        "question_id": question_id,
                        "category": category,
                        "question": question,
                        "expected_verses": [],
                        "retrieved_verses": [
                            result["verse_number"]
                            for result in results
                        ],
                        "similarities": [
                            result["similarity"]
                            for result in results
                        ],
                        "recall_at_1": False,
                        "recall_at_5": False,
                        "recall_at_10": False,
                        "recall_at_50": False,
                        "out_of_scope": True,
                    }
                )

                continue

            # -------------------------------------------------------
            # Normal in-scope question
            # -------------------------------------------------------

            category_totals[category] += 1

            hits = {}

            for k in TOP_K_VALUES:
                hit = calculate_recall(
                    results,
                    source_verses,
                    k,
                )

                hits[k] = hit

                if hit:
                    overall_hits[k] += 1
                    category_hits[category][k] += 1

            retrieved_verses = [
                result["verse_number"]
                for result in results
            ]

            detailed_results.append(
                {
                    "question_id": question_id,
                    "category": category,
                    "question": question,
                    "expected_verses": source_verses,
                    "retrieved_verses": retrieved_verses,
                    "similarities": [
                        result["similarity"]
                        for result in results
                    ],
                    "recall_at_1": hits[1],
                    "recall_at_5": hits[5],
                    "recall_at_10": hits[10],
                    "recall_at_50": hits[50],
                    "out_of_scope": False,
                }
            )

            print(
                f"    Expected : {source_verses}"
            )

            print(
                f"    Top 5    : {retrieved_verses[:5]}"
            )

            print(
                f"    "
                f"R@1={'[YES]' if hits[1] else '[NO] '} "
                f"R@5={'[YES]' if hits[5] else '[NO] '} "
                f"R@10={'[YES]' if hits[10] else '[NO] '} "
                f"R@50={'[YES]' if hits[50] else '[NO] '}"
            )

        # ----------------------------------------------------------------
        # Overall summary
        # ----------------------------------------------------------------

        in_scope_count = sum(category_totals.values())

        print()
        print("=" * 80)
        print("OVERALL RESULTS")
        print("=" * 80)

        print(f"In-scope questions : {in_scope_count}")
        print(
            f"Out-of-scope questions : "
            f"{len(out_of_scope_results)}"
        )
        print()

        for k in TOP_K_VALUES:
            if in_scope_count:
                recall = overall_hits[k] / in_scope_count
            else:
                recall = 0.0

            print(
                f"Recall@{k:<2} : "
                f"{overall_hits[k]:>3}/{in_scope_count:<3} "
                f"({recall * 100:.2f}%)"
            )

        # ----------------------------------------------------------------
        # Category results
        # ----------------------------------------------------------------

        print()
        print("=" * 80)
        print("CATEGORY RESULTS")
        print("=" * 80)

        for category in sorted(category_totals):

            total = category_totals[category]

            print()
            print(category)

            for k in TOP_K_VALUES:

                hits = category_hits[category][k]

                recall = hits / total if total else 0.0

                print(
                    f"  Recall@{k:<2}: "
                    f"{hits:>3}/{total:<3} "
                    f"({recall * 100:.2f}%)"
                )

        # ----------------------------------------------------------------
        # Out-of-scope analysis
        # ----------------------------------------------------------------

        print()
        print("=" * 80)
        print("OUT-OF-SCOPE RESULTS")
        print("=" * 80)

        for result in out_of_scope_results:
            if result["top_similarity"] is not None:
                print(
                    f"{result['question_id']} | "
                    f"Top verse: {result['top_result']} | "
                    f"Similarity: {result['top_similarity']:.4f}"
                )
            else:
                print(f"{result['question_id']} | No result")

        # ----------------------------------------------------------------
        # Save detailed JSON report
        # ----------------------------------------------------------------

        reports_dir = BACKEND_DIR / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        report_file = reports_dir / "retrieval_evaluation_report.json"

        report = {
            "total_questions": len(questions),
            "in_scope_questions": in_scope_count,
            "out_of_scope_questions": len(out_of_scope_results),
            "overall": {
                f"recall_at_{k}": (
                    overall_hits[k] / in_scope_count
                    if in_scope_count
                    else 0.0
                )
                for k in TOP_K_VALUES
            },
            "category_results": {
                category: {
                    f"recall_at_{k}": (
                        category_hits[category][k] / total
                        if total
                        else 0.0
                    )
                    for k in TOP_K_VALUES
                }
                for category, total in category_totals.items()
            },
            "out_of_scope_results": out_of_scope_results,
            "questions": detailed_results,
        }

        with report_file.open("w", encoding="utf-8") as file:
            json.dump(
                report,
                file,
                ensure_ascii=False,
                indent=2,
            )

        print()
        print("=" * 80)
        print("Evaluation completed.")
        print(f"Detailed report: {report_file}")
        print("=" * 80)

    finally:
        db.close()


if __name__ == "__main__":
    main()