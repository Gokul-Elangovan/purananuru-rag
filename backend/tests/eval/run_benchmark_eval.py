"""
====================================================================================================
PURANANURU RAG - COMPREHENSIVE BENCHMARK RUNNER
====================================================================================================
Runs evaluation across Tamil Exact, English Conceptual, Thanglish, Tamil Casual,
Out-of-Scope, and Random/Adversarial queries using the production retrieve() pipeline.
"""

import sys
import json
import time
from pathlib import Path

# Add project root and backend to sys.path
ROOT = Path(__file__).resolve().parents[3]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
if "app" in sys.modules and not hasattr(sys.modules["app"], "__path__"):
    del sys.modules["app"]

import runpy
app_mod = runpy.run_path(str(ROOT / "app.py"))
retrieve = app_mod["retrieve"]

EVAL_PATH = ROOT / "data" / "evaluation_questions.json"


def run_benchmark():
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        all_questions = json.load(f)

    # Group by category
    by_category = {}
    for q in all_questions:
        cat = q.get("category", "General")
        by_category.setdefault(cat, []).append(q)

    # Select representative samples from each category
    selected_tests = []

    # 1. Tamil Exact (5 queries)
    for q in by_category.get("Tamil Exact", [])[:5]:
        selected_tests.append({
            "id": q["question_id"],
            "type": "Tamil Exact",
            "query": q["question"],
            "expected_verses": q.get("source_verses", []),
            "expect_rejection": False,
        })

    # 2. English Conceptual (5 queries)
    for q in by_category.get("English Conceptual", [])[:5]:
        selected_tests.append({
            "id": q["question_id"],
            "type": "English Conceptual",
            "query": q["question"],
            "expected_verses": q.get("source_verses", []),
            "expect_rejection": False,
        })

    # 3. Thanglish (5 queries)
    for q in by_category.get("Thanglish", [])[:5]:
        selected_tests.append({
            "id": q["question_id"],
            "type": "Thanglish",
            "query": q["question"],
            "expected_verses": q.get("source_verses", []),
            "expect_rejection": False,
        })

    # 4. Tamil Casual (5 queries)
    for q in by_category.get("Tamil Casual", [])[:5]:
        selected_tests.append({
            "id": q["question_id"],
            "type": "Tamil Casual",
            "query": q["question"],
            "expected_verses": q.get("source_verses", []),
            "expect_rejection": False,
        })

    # 5. Out-of-Scope from JSON (3 queries)
    for q in by_category.get("Out-of-scope", [])[:3]:
        selected_tests.append({
            "id": q["question_id"],
            "type": "Out-of-Scope (General Knowledge)",
            "query": q["question"],
            "expected_verses": [],
            "expect_rejection": True,
        })

    # 6. Random / Adversarial queries (Custom)
    random_adversarial = [
        {"id": "RND_01", "type": "Random Gibberish", "query": "asdfghjkl qwerty zxcvbnm", "expected_verses": [], "expect_rejection": True},
        {"id": "RND_02", "type": "Mixed Garbage", "query": "xyz123 !!! ??? 9999", "expected_verses": [], "expect_rejection": True},
        {"id": "RND_03", "type": "Unrelated Tech", "query": "How to deploy a Docker container in Kubernetes?", "expected_verses": [], "expect_rejection": True},
        {"id": "MIX_01", "type": "Mixed Tamil+English", "query": "Kapilar poet wrote about which king பாரி?", "expected_verses": [105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120], "expect_rejection": False},
        {"id": "MIX_02", "type": "Mixed Thanglish+English", "query": "Tell me about Avvaiyar and Athiyaman friendship in Thanglish natpu", "expected_verses": [87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 235], "expect_rejection": False},
    ]
    selected_tests.extend(random_adversarial)

    print(f"Executing Benchmark on {len(selected_tests)} test cases...\n")

    results_table = []
    category_metrics = {}

    for test in selected_tests:
        qid = test["id"]
        qtype = test["type"]
        query = test["query"]
        expected = test["expected_verses"]
        expect_rej = test["expect_rejection"]

        t0 = time.perf_counter()
        try:
            retrieved, meta = retrieve(query, top_k=5)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            error = None
        except Exception as e:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            retrieved = []
            meta = {}
            error = str(e)

        # Evaluate Hit / Correct Rejection
        top1_verse = retrieved[0]["verse_number"] if retrieved else None
        top1_score = retrieved[0]["hybrid_score"] if retrieved else 0.0
        retrieved_verses = [r["verse_number"] for r in retrieved]

        if expect_rej:
            # Should return 0 results
            is_pass = len(retrieved) == 0
            detail = "Correctly Rejected (0 results)" if is_pass else f"False Positive (got {len(retrieved)} verses: {retrieved_verses})"
        else:
            if not retrieved:
                is_pass = False
                detail = "No verses returned (Miss)"
            elif expected:
                top1_hit = top1_verse in expected
                top5_hit = any(v in expected for v in retrieved_verses)
                is_pass = top5_hit
                if top1_hit:
                    detail = f"Top-1 Hit (Verse {top1_verse}, score={top1_score:.3f})"
                elif top5_hit:
                    detail = f"Top-5 Hit (Verse {top1_verse}, expected in {retrieved_verses})"
                else:
                    detail = f"Miss (Retrieved: {retrieved_verses}, Expected: {expected})"
            else:
                # Relevant verses returned
                is_pass = len(retrieved) > 0
                detail = f"Retrieved {len(retrieved)} verses (Top-1: Verse {top1_verse})"

        cat_stat = category_metrics.setdefault(qtype, {"total": 0, "passed": 0, "latencies": []})
        cat_stat["total"] += 1
        if is_pass:
            cat_stat["passed"] += 1
        cat_stat["latencies"].append(elapsed_ms)

        results_table.append({
            "id": qid,
            "type": qtype,
            "query": query,
            "latency_ms": elapsed_ms,
            "retrieved_count": len(retrieved),
            "top1_verse": top1_verse,
            "top1_score": top1_score,
            "expected": expected,
            "is_pass": is_pass,
            "detail": detail,
            "error": error
        })

    # Output detailed JSON report
    report_path = ROOT / "backend" / "tests" / "eval" / "benchmark_run_results.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"results": results_table, "categories": category_metrics}, f, indent=2, ensure_ascii=False)

    # Print Summary
    print(f"{'ID':<8} | {'Category':<22} | {'Time (ms)':<9} | {'Status':<6} | {'Top Result / Details'}")
    print("-" * 90)
    for r in results_table:
        status_str = "PASS" if r["is_pass"] else "FAIL"
        print(f"{r['id']:<8} | {r['type'][:22]:<22} | {r['latency_ms']:>7.1f}ms | {status_str:<6} | {r['detail']}")

    print("\n" + "=" * 60)
    print("CATEGORY BREAKDOWN:")
    print("=" * 60)
    total_passed = sum(c["passed"] for c in category_metrics.values())
    total_tests = sum(c["total"] for c in category_metrics.values())
    avg_total_latency = sum(sum(c["latencies"]) for c in category_metrics.values()) / total_tests

    for cat, stat in category_metrics.items():
        avg_lat = sum(stat["latencies"]) / len(stat["latencies"])
        pct = (stat["passed"] / stat["total"]) * 100
        print(f"• {cat:<32}: {stat['passed']}/{stat['total']} ({pct:5.1f}%) | Avg Latency: {avg_lat:.1f}ms")

    print("-" * 60)
    print(f"TOTAL: {total_passed}/{total_tests} ({(total_passed/total_tests)*100:.1f}%) | Overall Avg Latency: {avg_total_latency:.1f}ms")
    print(f"Results saved to: {report_path}")


if __name__ == "__main__":
    run_benchmark()
