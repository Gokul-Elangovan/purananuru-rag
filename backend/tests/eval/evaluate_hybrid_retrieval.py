"""
====================================================================================================
PURANANURU RAG - HYBRID RETRIEVAL BENCHMARK EVALUATOR
====================================================================================================

PURPOSE:
    Evaluates Hybrid Retrieval V1 performance (0.7 Dense BGE-M3 + 0.3 Lexical TSVECTOR) across
    benchmark question suite (data/evaluation_questions.json). Calculates Recall@1, @5, @10, @50.

EXECUTION ROLE:
    [Evaluation & Benchmark Script] - Measures retrieval quality metrics.

TECHNIQUES & ALGORITHMS:
    - Recall@K Metric Calculation: Evaluates presence of expected ground-truth verse numbers.
    - Category Breakdown Analysis: Segments performance by query category (exact quotes, theme search, etc.).
    - Automated Report Export: Writes evaluation JSON output to backend/reports/hybrid_retrieval_evaluation_report.json.

HOW IT WORKS:
    1. Loads evaluation dataset (data/evaluation_questions.json).
    2. Runs HybridRetrievalService.search() for each test query.
    3. Calculates Recall@1, Recall@5, Recall@10, and Recall@50.
    4. Computes per-category accuracy breakdowns.
    5. Saves detailed execution metrics report to backend/reports/.

LOGGING & ERROR TRACING:
    Logs evaluation progress and exports report artifacts.
====================================================================================================
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent
EVALUATION_FILE = PROJECT_ROOT / "data" / "evaluation_questions.json"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
from app.database import SessionLocal
from app.rag.hybrid_retrieval import HybridRetrievalService
from app.rag.query_processing import QueryProcessor

TOP_K_VALUES = [1, 5, 10, 50]


def load_questions(filepath: Path | None = None) -> tuple[list[dict], Path]:
    target_file = filepath if filepath else EVALUATION_FILE
    if not target_file.exists():
        raise FileNotFoundError(f"Evaluation file not found: {target_file}")

    with target_file.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list):
        raise ValueError(f"{target_file.name} must contain a JSON array.")

    return questions, target_file


def is_relevant_result(result: dict, source_verses: list[int]) -> bool:
    return result["verse_number"] in source_verses


def calculate_recall(results: list[dict], source_verses: list[int], k: int) -> bool:
    top_k_results = results[:k]
    return any(is_relevant_result(result, source_verses) for result in top_k_results)


def save_checkpoint(report_file: Path, report: dict):
    with report_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

def load_checkpoint(report_file: Path) -> dict:
    if report_file.exists():
        try:
            with report_file.open("r", encoding="utf-8") as file:
                return json.load(file)
        except json.JSONDecodeError:
            pass
    return None

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    custom_path = None
    if len(sys.argv) > 1:
        arg_path = Path(sys.argv[1])
        if not arg_path.is_absolute():
            arg_path = (PROJECT_ROOT / sys.argv[1]).resolve()
        custom_path = arg_path

    questions, active_file = load_questions(custom_path)

    print("=" * 80)
    print("PURANANURU RAG - HYBRID RETRIEVAL EVALUATION (CHECKPOINT ENABLED)")
    print("=" * 80)
    print(f"Dataset File    : {active_file.name}")
    print(f"Total questions : {len(questions)}")

    reports_dir = BACKEND_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_suffix = f"_{active_file.stem}" if active_file != EVALUATION_FILE else ""
    report_file = reports_dir / f"hybrid_retrieval_evaluation_report{report_suffix}.json"

    # Load from checkpoint if it exists
    checkpoint = load_checkpoint(report_file)
    if checkpoint and "questions" in checkpoint:
        detailed_results = checkpoint["questions"]
        out_of_scope_results = checkpoint.get("out_of_scope_results", [])
        processed_ids = {q["question_id"] for q in detailed_results} | {q["question_id"] for q in out_of_scope_results}
        print(f"Found existing checkpoint! Resuming... ({len(processed_ids)} already completed)")
    else:
        detailed_results = []
        out_of_scope_results = []
        processed_ids = set()

    db = SessionLocal()

    try:
        retrieval_service = HybridRetrievalService(db)
        processor = QueryProcessor()

        for index, item in enumerate(questions, start=1):
            question_id = item["question_id"]
            if question_id in processed_ids:
                continue

            category = item["category"]
            question = item["question"]
            source_verses = item.get("source_verses", [])

            print(f"[{index}/{len(questions)}] {question_id} | {category}")

            processed = processor.process(question)
            results = retrieval_service.search(
                query=processed.normalized_query,
                transliterated_query=processed.transliterated_query,
                script_type=processed.script,
                top_k=50,
                poet=processed.extracted_author,
                thinai=processed.extracted_thinai,
                verse_number=processed.extracted_verse_number,
                lexical_expansion=processed.lexical_expansion,
            )

            if not source_verses:
                top_result = results[0] if results else None
                out_of_scope_results.append({
                    "question_id": question_id,
                    "category": category,
                    "question": question,
                    "top_result": top_result["verse_number"] if top_result else "None",
                    "top_similarity": top_result.get("similarity") if top_result else None,
                })
                print(f"    OUT-OF-SCOPE | Top result: {out_of_scope_results[-1]['top_result']}")
            else:
                retrieved_verses = [r["verse_number"] for r in results]
                detailed_results.append({
                    "question_id": question_id,
                    "category": category,
                    "question": question,
                    "expected_verses": source_verses,
                    "retrieved_verses": retrieved_verses,
                    "recall_at_1": calculate_recall(results, source_verses, 1),
                    "recall_at_5": calculate_recall(results, source_verses, 5),
                    "recall_at_10": calculate_recall(results, source_verses, 10),
                    "recall_at_50": calculate_recall(results, source_verses, 50),
                    "out_of_scope": False,
                })
                print(f"    Expected : {source_verses}")
                print(f"    Top 5    : {retrieved_verses[:5]}")

            # Save checkpoint after every question
            report = {
                "total_questions": len(questions),
                "out_of_scope_results": out_of_scope_results,
                "questions": detailed_results,
            }
            save_checkpoint(report_file, report)

        # ---------------------------------------------------------
        # AGGREGATE SUMMARY & BENCHMARK METRICS
        # ---------------------------------------------------------
        n_in_scope = len(detailed_results)
        n_out_scope = len(out_of_scope_results)

        r1_count = sum(1 for q in detailed_results if q["recall_at_1"])
        r5_count = sum(1 for q in detailed_results if q["recall_at_5"])
        r10_count = sum(1 for q in detailed_results if q["recall_at_10"])
        r50_count = sum(1 for q in detailed_results if q["recall_at_50"])

        r1_pct = (r1_count / n_in_scope * 100) if n_in_scope else 0.0
        r5_pct = (r5_count / n_in_scope * 100) if n_in_scope else 0.0
        r10_pct = (r10_count / n_in_scope * 100) if n_in_scope else 0.0
        r50_pct = (r50_count / n_in_scope * 100) if n_in_scope else 0.0

        # Mean Reciprocal Rank (MRR)
        rr_sum = 0.0
        for q in detailed_results:
            expected = set(q["expected_verses"])
            for rank, v in enumerate(q["retrieved_verses"], start=1):
                if v in expected:
                    rr_sum += 1.0 / rank
                    break
        mrr = (rr_sum / n_in_scope) if n_in_scope else 0.0

        # Category breakdowns
        categories = defaultdict(lambda: {"total": 0, "r1": 0, "r5": 0, "r10": 0})
        for q in detailed_results:
            cat = q["category"]
            categories[cat]["total"] += 1
            if q["recall_at_1"]:
                categories[cat]["r1"] += 1
            if q["recall_at_5"]:
                categories[cat]["r5"] += 1
            if q["recall_at_10"]:
                categories[cat]["r10"] += 1

        summary = {
            "total_questions": len(questions),
            "in_scope_questions": n_in_scope,
            "out_of_scope_questions": n_out_scope,
            "overall_metrics": {
                "recall_at_1": round(r1_pct, 2),
                "recall_at_5": round(r5_pct, 2),
                "recall_at_10": round(r10_pct, 2),
                "recall_at_50": round(r50_pct, 2),
                "mrr": round(mrr, 4),
            },
            "category_metrics": {
                cat: {
                    "count": data["total"],
                    "recall_at_1": round(data["r1"] / data["total"] * 100, 2),
                    "recall_at_5": round(data["r5"] / data["total"] * 100, 2),
                    "recall_at_10": round(data["r10"] / data["total"] * 100, 2),
                }
                for cat, data in categories.items()
            },
        }

        report["summary"] = summary
        save_checkpoint(report_file, report)

        print("\n" + "=" * 80)
        print("PURANANURU RAG - HYBRID RETRIEVAL BENCHMARK SUMMARY")
        print("=" * 80)
        print(f"Total Questions Evaluated : {len(questions)}")
        print(f"In-Scope Questions        : {n_in_scope}")
        print(f"Out-of-Scope Questions    : {n_out_scope}")
        print("-" * 80)
        print(f"Recall@1  (Hit@1)         : {r1_count}/{n_in_scope} ({r1_pct:.2f}%)")
        print(f"Recall@5  (Hit@5)         : {r5_count}/{n_in_scope} ({r5_pct:.2f}%)")
        print(f"Recall@10 (Hit@10)        : {r10_count}/{n_in_scope} ({r10_pct:.2f}%)")
        print(f"Recall@50 (Hit@50)        : {r50_count}/{n_in_scope} ({r50_pct:.2f}%)")
        print(f"Mean Reciprocal Rank (MRR): {mrr:.4f}")
        print("-" * 80)
        print("CATEGORY PERFORMANCE BREAKDOWN:")
        print(f"{'Category':<30} | {'Count':<6} | {'Recall@1':<10} | {'Recall@5':<10} | {'Recall@10':<10}")
        print("-" * 75)
        for cat, data in sorted(summary["category_metrics"].items()):
            print(f"{cat:<30} | {data['count']:<6} | {data['recall_at_1']:>7.1f}%  | {data['recall_at_5']:>7.1f}%  | {data['recall_at_10']:>8.1f}%")
        print("=" * 80)
        print(f"Detailed report saved to: {report_file}")
        print("=" * 80)

    finally:
        db.close()


if __name__ == "__main__":
    main()
