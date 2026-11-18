"""
====================================================================================================
PURANANURU RAG - COMPREHENSIVE RETRIEVAL EVALUATION (Memory-Optimized)
====================================================================================================

PURPOSE:
    Full CLI evaluation across ALL query categories. Runs hybrid search WITHOUT the heavy
    local CrossEncoder reranker (which causes OOM on 14GB systems). Instead tracks
    dense rank, lexical rank, and hybrid fusion rank for analysis.
    
    Separately tracks: what would reranking need to fix.

EXECUTION:
    python backend/tests/comprehensive_eval.py
====================================================================================================
"""

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

# Fix encoding for Tamil output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Set thread limits BEFORE importing torch
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

# Setup paths
_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent
EVALUATION_FILE = PROJECT_ROOT / "data" / "evaluation_questions.json"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv
load_dotenv(BACKEND_DIR / ".env")

# Override JINA_API_KEY to prevent API calls that waste time
os.environ["JINA_API_KEY"] = ""

from app.database import SessionLocal
from app.rag.embedding import EmbeddingService
from app.rag.query_processing import QueryProcessor
from app.utils.text_normalizer import normalize_text
from app.models import Verse, VerseEmbedding

from sqlalchemy import func, select
import re


def load_questions() -> list[dict]:
    with EVALUATION_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def classify_category(category: str) -> str:
    """Map raw category to our standardized groups."""
    cat_lower = category.lower()
    if "english conceptual" in cat_lower:
        return "English Conceptual"
    elif "tamil exact" in cat_lower:
        return "Tamil Exact (Classical)"
    elif "tamil casual" in cat_lower:
        return "Tamil Casual (Modern/Colloquial)"
    elif "thanglish" in cat_lower:
        return "Thanglish"
    elif "exact" in cat_lower or "literary" in cat_lower or "terminology" in cat_lower:
        return "Literary Terminology"
    elif "thinai" in cat_lower:
        return "Thinai-specific"
    elif "out-of-scope" in cat_lower or "out_of_scope" in cat_lower:
        return "Out-of-scope"
    else:
        return category


EMBEDDING_TYPE = "verse"
MODEL_NAME = "sentence-transformers/LaBSE"


class LightweightHybridSearch:
    """
    Lightweight hybrid search that runs dense + lexical without loading the 
    heavy CrossEncoder reranker model. Saves ~1.5GB RAM.
    """
    def __init__(self, db, embedding_service):
        self.db = db
        self.embedding_service = embedding_service

    def dense_search(self, query: str, limit: int = 50, poet=None, thinai=None):
        query_embedding = self.embedding_service.encode([query])[0]
        distance = VerseEmbedding.embedding.cosine_distance(query_embedding)
        similarity = (1 - distance).label("similarity")

        stmt = (
            select(
                Verse.id,
                Verse.verse_number,
                Verse.title,
                Verse.text_original,
                Verse.explanation_tamil,
                Verse.explanation_english,
                Verse.thinai,
                Verse.thurai,
                similarity,
            )
            .join(VerseEmbedding, VerseEmbedding.verse_id == Verse.id)
            .where(
                VerseEmbedding.embedding_type == EMBEDDING_TYPE,
                VerseEmbedding.model_name == MODEL_NAME,
            )
        )

        if poet:
            stmt = stmt.where(Verse.poet.ilike(f"%{poet}%"))
        if thinai:
            stmt = stmt.where(Verse.thinai.ilike(f"%{thinai}%"))

        stmt = stmt.order_by(distance).limit(limit)
        rows = self.db.execute(stmt).all()
        return [
            {
                "verse_id": row.id,
                "verse_number": row.verse_number,
                "title": row.title,
                "similarity": float(row.similarity),
            }
            for row in rows
        ]

    def lexical_search(self, query: str, limit: int = 50, poet=None, thinai=None):
        cleaned_query = normalize_text(query)
        if not cleaned_query:
            return []

        sanitized = re.sub(r"[^\w\s\u0b80-\u0bff]", " ", cleaned_query).strip()
        search_term = sanitized if sanitized else cleaned_query

        def apply_filters(stmt):
            if poet:
                stmt = stmt.where(Verse.poet.ilike(f"%{poet}%"))
            if thinai:
                stmt = stmt.where(Verse.thinai.ilike(f"%{thinai}%"))
            return stmt

        rows = []
        try:
            ts_query = func.websearch_to_tsquery("simple", search_term)
            ts_rank = func.ts_rank_cd(Verse.search_vector, ts_query).label("rank")
            stmt = (
                select(Verse.id, Verse.verse_number, Verse.title, ts_rank)
                .where(Verse.search_vector.op("@@")(ts_query))
            )
            stmt = apply_filters(stmt).order_by(ts_rank.desc()).limit(limit)
            rows = self.db.execute(stmt).all()
        except Exception:
            self.db.rollback()
            try:
                ts_query = func.plainto_tsquery("simple", search_term)
                ts_rank = func.ts_rank_cd(Verse.search_vector, ts_query).label("rank")
                stmt = (
                    select(Verse.id, Verse.verse_number, Verse.title, ts_rank)
                    .where(Verse.search_vector.op("@@")(ts_query))
                )
                stmt = apply_filters(stmt).order_by(ts_rank.desc()).limit(limit)
                rows = self.db.execute(stmt).all()
            except Exception:
                self.db.rollback()
                return []

        if not rows and len(search_term.split()) > 1:
            words = [w for w in search_term.split() if len(w) > 1]
            if words:
                or_query_str = " | ".join(words)
                try:
                    or_ts_query = func.to_tsquery("simple", or_query_str)
                    or_ts_rank = func.ts_rank_cd(Verse.search_vector, or_ts_query).label("rank")
                    or_stmt = (
                        select(Verse.id, Verse.verse_number, Verse.title, or_ts_rank)
                        .where(Verse.search_vector.op("@@")(or_ts_query))
                    )
                    or_stmt = apply_filters(or_stmt).order_by(or_ts_rank.desc()).limit(limit)
                    rows = self.db.execute(or_stmt).all()
                except Exception:
                    self.db.rollback()

        return [
            {
                "verse_id": row.id,
                "verse_number": row.verse_number,
                "title": row.title,
                "lexical_score": float(row.rank),
            }
            for row in rows
        ]

    def hybrid_search(self, query, transliterated_query=None, script_type="unknown",
                      top_k=50, poet=None, thinai=None):
        normalized_query = normalize_text(query) or query
        lex_query = transliterated_query if transliterated_query else normalized_query

        # Dense search
        dense_results = self.dense_search(normalized_query, limit=50, poet=poet, thinai=thinai)

        if transliterated_query and transliterated_query != normalized_query:
            dense_translit = self.dense_search(transliterated_query, limit=50, poet=poet, thinai=thinai)
            dense_dict = {r["verse_id"]: r for r in dense_results}
            for r in dense_translit:
                vid = r["verse_id"]
                if vid not in dense_dict or r["similarity"] > dense_dict[vid]["similarity"]:
                    dense_dict[vid] = r
            dense_results = list(dense_dict.values())

        # Lexical search
        lexical_results = self.lexical_search(lex_query, limit=50, poet=poet, thinai=thinai)

        # Dynamic weighting
        if script_type == "tamil":
            dense_weight = 0.4
            keyword_weight = 0.6
        else:
            dense_weight = 0.85
            keyword_weight = 0.15

        # Normalize scores
        dense_scores = {}
        if dense_results:
            max_d = max(r["similarity"] for r in dense_results)
            min_d = min(r["similarity"] for r in dense_results)
            diff_d = max_d - min_d
            for r in dense_results:
                vid = r["verse_id"]
                dense_scores[vid] = (r["similarity"] - min_d) / diff_d if diff_d > 0 else (1.0 if max_d > 0 else 0.0)

        lexical_scores = {}
        if lexical_results:
            max_l = max(r["lexical_score"] for r in lexical_results)
            min_l = min(r["lexical_score"] for r in lexical_results)
            diff_l = max_l - min_l
            for r in lexical_results:
                vid = r["verse_id"]
                lexical_scores[vid] = (r["lexical_score"] - min_l) / diff_l if diff_l > 0 else (1.0 if max_l > 0 else 0.0)

        # Merge
        verse_details = {}
        for rank, r in enumerate(sorted(dense_results, key=lambda x: x["similarity"], reverse=True), 1):
            vid = r["verse_id"]
            verse_details[vid] = {
                **r,
                "dense_rank": rank,
                "lexical_rank": None,
                "norm_dense_score": dense_scores.get(vid, 0.0),
                "norm_lexical_score": 0.0,
            }

        for rank, r in enumerate(lexical_results, 1):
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

        # Compute hybrid scores
        for vid, details in verse_details.items():
            h_score = dense_weight * details["norm_dense_score"] + keyword_weight * details["norm_lexical_score"]
            details["hybrid_score"] = h_score

        sorted_vids = sorted(verse_details.keys(), key=lambda vid: verse_details[vid]["hybrid_score"], reverse=True)

        final = [verse_details[vid] for vid in sorted_vids[:top_k]]

        # Also return separate dense/lexical rankings for analysis
        dense_ranking = [r["verse_number"] for r in sorted(dense_results, key=lambda x: x["similarity"], reverse=True)]
        lexical_ranking = [r["verse_number"] for r in lexical_results]

        return final, dense_ranking, lexical_ranking, {
            "dense_weight": dense_weight,
            "keyword_weight": keyword_weight,
            "dense_count": len(dense_results),
            "lexical_count": len(lexical_results),
        }


def run_evaluation():
    questions = load_questions()
    total = len(questions)

    print("=" * 90)
    print("  PURANANURU RAG - COMPREHENSIVE RETRIEVAL QUALITY EVALUATION")
    print("  (Memory-Optimized: No CrossEncoder Reranker)")
    print("=" * 90)
    print(f"  Total questions   : {total}")
    print(f"  Evaluation file   : {EVALUATION_FILE}")
    print("=" * 90)

    # Initialize
    print("\n[INIT] Loading database session...")
    db = SessionLocal()

    print("[INIT] Loading LaBSE embedding model only (skipping heavy CrossEncoder)...")
    start_init = time.time()
    embedding_service = EmbeddingService()
    search_service = LightweightHybridSearch(db, embedding_service)
    processor = QueryProcessor()
    init_time = time.time() - start_init
    print(f"[INIT] Services loaded in {init_time:.1f}s")

    # Results
    all_results = []
    oos_results = []
    failures = []
    total_time = 0

    reports_dir = BACKEND_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_file = reports_dir / "comprehensive_eval_report.json"
    checkpoint_file = reports_dir / "comprehensive_eval_checkpoint.json"

    # Load checkpoint
    processed_ids = set()
    if checkpoint_file.exists():
        try:
            with checkpoint_file.open("r", encoding="utf-8") as f:
                checkpoint = json.load(f)
            all_results = checkpoint.get("results", [])
            oos_results = checkpoint.get("oos_results", [])
            processed_ids = {r["question_id"] for r in all_results} | {r["question_id"] for r in oos_results}
            print(f"[CHECKPOINT] Resuming ({len(processed_ids)}/{total} done)")
        except:
            pass

    print(f"\n{'─'*100}")
    print(f"  {'#':>3} │ {'QID':<5} │ {'Category':<35} │ {'H@1':>3} │ {'H@5':>3} │ {'H@50':>4} │ {'Rank':>6} │ {'Time':>5}")
    print(f"{'─'*100}")

    try:
        for idx, item in enumerate(questions, start=1):
            qid = item["question_id"]
            if qid in processed_ids:
                continue

            category_raw = item["category"]
            category = classify_category(category_raw)
            question = item["question"]
            source_verses = item.get("source_verses", [])

            q_start = time.time()
            try:
                processed = processor.process(question)
                results, dense_ranking, lexical_ranking, search_meta = search_service.hybrid_search(
                    query=processed.normalized_query,
                    transliterated_query=processed.transliterated_query,
                    script_type=processed.script,
                    top_k=50,
                    poet=processed.extracted_author,
                    thinai=processed.extracted_thinai,
                )
            except Exception as e:
                print(f"  {idx:>3} │ {qid:<5} │ {category:<35} │ ERROR: {e}")
                continue
            q_time = time.time() - q_start
            total_time += q_time

            retrieved_verses = [r["verse_number"] for r in results]

            if not source_verses:
                oos_entry = {
                    "question_id": qid,
                    "category": category,
                    "question": question,
                    "script_type": processed.script,
                    "top_result": retrieved_verses[0] if retrieved_verses else None,
                    "query_time_s": round(q_time, 2),
                }
                oos_results.append(oos_entry)
                print(f"  {idx:>3} │ {qid:<5} │ {category:<35} │ OOS │     │      │        │ {q_time:.1f}s")
                # Save checkpoint
                with checkpoint_file.open("w", encoding="utf-8") as f:
                    json.dump({"results": all_results, "oos_results": oos_results}, f, ensure_ascii=False, indent=2)
                continue

            hit_1 = any(r["verse_number"] in source_verses for r in results[:1])
            hit_3 = any(r["verse_number"] in source_verses for r in results[:3])
            hit_5 = any(r["verse_number"] in source_verses for r in results[:5])
            hit_10 = any(r["verse_number"] in source_verses for r in results[:10])
            hit_50 = any(r["verse_number"] in source_verses for r in results[:50])

            # Find actual rank in hybrid
            actual_rank = None
            for rank, r in enumerate(results, 1):
                if r["verse_number"] in source_verses:
                    actual_rank = rank
                    break

            # Find rank in dense-only
            dense_rank = None
            for rank, vn in enumerate(dense_ranking, 1):
                if vn in source_verses:
                    dense_rank = rank
                    break

            # Find rank in lexical-only
            lexical_rank = None
            for rank, vn in enumerate(lexical_ranking, 1):
                if vn in source_verses:
                    lexical_rank = rank
                    break

            result_entry = {
                "question_id": qid,
                "category": category,
                "category_raw": category_raw,
                "question": question,
                "script_type": processed.script,
                "is_thanglish": processed.is_thanglish,
                "transliterated": processed.transliterated_query,
                "expected_verses": source_verses,
                "retrieved_top5": retrieved_verses[:5],
                "hit_at_1": hit_1,
                "hit_at_3": hit_3,
                "hit_at_5": hit_5,
                "hit_at_10": hit_10,
                "hit_at_50": hit_50,
                "actual_rank_hybrid": actual_rank,
                "actual_rank_dense": dense_rank,
                "actual_rank_lexical": lexical_rank,
                "dense_weight": search_meta["dense_weight"],
                "keyword_weight": search_meta["keyword_weight"],
                "dense_candidates": search_meta["dense_count"],
                "lexical_candidates": search_meta["lexical_count"],
                "query_time_s": round(q_time, 2),
            }
            all_results.append(result_entry)

            h1 = "✓" if hit_1 else "✗"
            h5 = "✓" if hit_5 else "✗"
            h50 = "✓" if hit_50 else "✗"
            rank_str = f"#{actual_rank}" if actual_rank else "MISS"
            print(f"  {idx:>3} │ {qid:<5} │ {category:<35} │  {h1}  │  {h5}  │  {h50}   │ {rank_str:>6} │ {q_time:.1f}s")

            if not hit_1:
                failures.append(result_entry)

            # Save checkpoint
            with checkpoint_file.open("w", encoding="utf-8") as f:
                json.dump({"results": all_results, "oos_results": oos_results}, f, ensure_ascii=False, indent=2)

    finally:
        db.close()

    # ==================== COMPUTE SUMMARY METRICS ====================
    print(f"\n{'═'*100}")
    print("  EVALUATION COMPLETE — COMPUTING METRICS")
    print(f"{'═'*100}")

    in_scope = [r for r in all_results if r["expected_verses"]]
    total_in_scope = len(in_scope)

    if total_in_scope == 0:
        print("  No in-scope results to analyze.")
        return

    overall_hit1 = sum(1 for r in in_scope if r["hit_at_1"])
    overall_hit3 = sum(1 for r in in_scope if r["hit_at_3"])
    overall_hit5 = sum(1 for r in in_scope if r["hit_at_5"])
    overall_hit10 = sum(1 for r in in_scope if r["hit_at_10"])
    overall_hit50 = sum(1 for r in in_scope if r["hit_at_50"])

    pct = lambda n, d: f"{100*n/d:.1f}%" if d > 0 else "N/A"

    print(f"\n  ┌─────────────────────────────────────────────────────┐")
    print(f"  │  OVERALL METRICS ({total_in_scope} in-scope questions)           │")
    print(f"  ├──────────┬──────────────┬──────────────────────────┤")
    print(f"  │ Metric   │ Count        │ Percentage               │")
    print(f"  ├──────────┼──────────────┼──────────────────────────┤")
    print(f"  │ Hit@1    │ {overall_hit1:>3}/{total_in_scope:<3}       │ {pct(overall_hit1, total_in_scope):>8}                   │")
    print(f"  │ Hit@3    │ {overall_hit3:>3}/{total_in_scope:<3}       │ {pct(overall_hit3, total_in_scope):>8}                   │")
    print(f"  │ Hit@5    │ {overall_hit5:>3}/{total_in_scope:<3}       │ {pct(overall_hit5, total_in_scope):>8}                   │")
    print(f"  │ Hit@10   │ {overall_hit10:>3}/{total_in_scope:<3}       │ {pct(overall_hit10, total_in_scope):>8}                   │")
    print(f"  │ Hit@50   │ {overall_hit50:>3}/{total_in_scope:<3}       │ {pct(overall_hit50, total_in_scope):>8}                   │")
    print(f"  └──────────┴──────────────┴──────────────────────────┘")

    # Per-category breakdown
    categories = defaultdict(lambda: {"total": 0, "h1": 0, "h3": 0, "h5": 0, "h10": 0, "h50": 0,
                                       "dense_wins": 0, "lexical_wins": 0, "both_miss": 0, "times": []})
    for r in in_scope:
        cat = r["category"]
        categories[cat]["total"] += 1
        if r["hit_at_1"]: categories[cat]["h1"] += 1
        if r["hit_at_3"]: categories[cat]["h3"] += 1
        if r["hit_at_5"]: categories[cat]["h5"] += 1
        if r["hit_at_10"]: categories[cat]["h10"] += 1
        if r["hit_at_50"]: categories[cat]["h50"] += 1
        categories[cat]["times"].append(r["query_time_s"])

        # Analyze which channel found it
        dr = r.get("actual_rank_dense")
        lr = r.get("actual_rank_lexical")
        if dr and dr <= 5 and (not lr or lr > 5):
            categories[cat]["dense_wins"] += 1
        elif lr and lr <= 5 and (not dr or dr > 5):
            categories[cat]["lexical_wins"] += 1
        elif not dr and not lr:
            categories[cat]["both_miss"] += 1

    print(f"\n  PER-CATEGORY BREAKDOWN")
    print(f"  {'─'*100}")
    print(f"  {'Category':<35} │ {'N':>3} │ {'Hit@1':>8} │ {'Hit@3':>8} │ {'Hit@5':>8} │ {'Hit@10':>8} │ {'Hit@50':>8}")
    print(f"  {'─'*100}")

    category_summary = {}
    for cat in sorted(categories.keys()):
        c = categories[cat]
        n = c["total"]
        h1p = f"{c['h1']}/{n} {pct(c['h1'], n):>5}"
        h3p = f"{c['h3']}/{n} {pct(c['h3'], n):>5}"
        h5p = f"{c['h5']}/{n} {pct(c['h5'], n):>5}"
        h10p = f"{c['h10']}/{n} {pct(c['h10'], n):>5}"
        h50p = f"{c['h50']}/{n} {pct(c['h50'], n):>5}"
        print(f"  {cat:<35} │ {n:>3} │ {h1p:>8} │ {h3p:>8} │ {h5p:>8} │ {h10p:>8} │ {h50p:>8}")
        category_summary[cat] = {
            "total": n,
            "hit_at_1": c["h1"], "hit_at_1_pct": round(100*c["h1"]/n, 1),
            "hit_at_3": c["h3"], "hit_at_3_pct": round(100*c["h3"]/n, 1),
            "hit_at_5": c["h5"], "hit_at_5_pct": round(100*c["h5"]/n, 1),
            "hit_at_10": c["h10"], "hit_at_10_pct": round(100*c["h10"]/n, 1),
            "hit_at_50": c["h50"], "hit_at_50_pct": round(100*c["h50"]/n, 1),
            "dense_wins_top5": c["dense_wins"],
            "lexical_wins_top5": c["lexical_wins"],
            "both_miss": c["both_miss"],
            "avg_query_time_s": round(sum(c["times"])/len(c["times"]), 2) if c["times"] else 0,
        }

    # Script-type breakdown
    script_cats = defaultdict(lambda: {"total": 0, "h1": 0, "h3": 0, "h5": 0, "h10": 0, "h50": 0})
    for r in in_scope:
        st = r["script_type"]
        script_cats[st]["total"] += 1
        if r["hit_at_1"]: script_cats[st]["h1"] += 1
        if r["hit_at_3"]: script_cats[st]["h3"] += 1
        if r["hit_at_5"]: script_cats[st]["h5"] += 1
        if r["hit_at_10"]: script_cats[st]["h10"] += 1
        if r["hit_at_50"]: script_cats[st]["h50"] += 1

    print(f"\n  SCRIPT-TYPE BREAKDOWN")
    print(f"  {'─'*80}")
    for st in sorted(script_cats.keys()):
        s = script_cats[st]
        n = s["total"]
        print(f"  Script={st:<8} │ N={n:>3} │ H@1={s['h1']}/{n} ({pct(s['h1'],n):>5}) │ H@5={s['h5']}/{n} ({pct(s['h5'],n):>5}) │ H@50={s['h50']}/{n} ({pct(s['h50'],n):>5})")

    # Dense vs Lexical analysis
    print(f"\n  DENSE vs LEXICAL ANALYSIS (where does the correct result rank better?)")
    print(f"  {'─'*100}")
    for r in in_scope:
        if r["hit_at_50"] and not r["hit_at_1"]:
            dr = r.get("actual_rank_dense")
            lr = r.get("actual_rank_lexical")
            hr = r.get("actual_rank_hybrid")
            dr_str = f"#{dr}" if dr is not None else "MISS"
            lr_str = f"#{lr}" if lr is not None else "MISS"
            hr_str = f"#{hr}" if hr is not None else "MISS"
            dw = r.get("dense_weight")
            kw = r.get("keyword_weight")
            dw_str = f"{dw:.1f}" if isinstance(dw, (int, float)) else "N/A"
            kw_str = f"{kw:.1f}" if isinstance(kw, (int, float)) else "N/A"
            print(f"  [{r['question_id']}] {r['category']:<30} │ Dense:{dr_str:<6} │ Lex:{lr_str:<6} │ Hybrid:{hr_str:<6} │ w={dw_str}/{kw_str}")

    # Failure analysis
    total_failures = [r for r in in_scope if not r["hit_at_1"]]
    pool_failures = [r for r in in_scope if not r["hit_at_50"]]

    print(f"\n  FAILURE SUMMARY")
    print(f"  {'─'*80}")
    print(f"  Total Hit@1 failures  : {len(total_failures)}/{total_in_scope}")
    print(f"  Pool failures (H@50)  : {len(pool_failures)}/{total_in_scope} (not in top-50 candidates)")
    print(f"  Ranking failures      : {len(total_failures) - len(pool_failures)}/{total_in_scope} (in pool but wrong rank)")

    if pool_failures:
        print(f"\n  CRITICAL POOL FAILURES (not found in top-50 at all):")
        for f in pool_failures:
            print(f"  [{f['question_id']}] {f['category']}")
            print(f"    Q: {f['question'][:90]}")
            print(f"    Expected: {f['expected_verses']} | Script: {f['script_type']} | Thanglish: {f['is_thanglish']}")
            print(f"    Dense rank: {f.get('actual_rank_dense', 'MISS')} | Lexical rank: {f.get('actual_rank_lexical', 'MISS')}")
            print()

    # Save report
    full_report = {
        "evaluation_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_questions": total,
        "in_scope_questions": total_in_scope,
        "out_of_scope_questions": len(oos_results),
        "reranker_status": "DISABLED (memory optimization - no CrossEncoder loaded)",
        "overall_metrics": {
            "hit_at_1": overall_hit1, "hit_at_1_pct": round(100*overall_hit1/total_in_scope, 1),
            "hit_at_3": overall_hit3, "hit_at_3_pct": round(100*overall_hit3/total_in_scope, 1),
            "hit_at_5": overall_hit5, "hit_at_5_pct": round(100*overall_hit5/total_in_scope, 1),
            "hit_at_10": overall_hit10, "hit_at_10_pct": round(100*overall_hit10/total_in_scope, 1),
            "hit_at_50": overall_hit50, "hit_at_50_pct": round(100*overall_hit50/total_in_scope, 1),
        },
        "category_breakdown": category_summary,
        "script_type_breakdown": {st: dict(s) for st, s in script_cats.items()},
        "detailed_results": all_results,
        "out_of_scope_results": oos_results,
        "pool_failures": [
            {
                "question_id": f["question_id"],
                "category": f["category"],
                "script_type": f["script_type"],
                "question": f["question"],
                "expected": f["expected_verses"],
                "dense_rank": f.get("actual_rank_dense"),
                "lexical_rank": f.get("actual_rank_lexical"),
            }
            for f in pool_failures
        ],
        "ranking_failures": [
            {
                "question_id": f["question_id"],
                "category": f["category"],
                "script_type": f["script_type"],
                "question": f["question"],
                "expected": f["expected_verses"],
                "got_top5": f["retrieved_top5"],
                "actual_rank_hybrid": f.get("actual_rank_hybrid"),
                "actual_rank_dense": f.get("actual_rank_dense"),
                "actual_rank_lexical": f.get("actual_rank_lexical"),
            }
            for f in total_failures if f["hit_at_50"]
        ],
        "total_eval_time_s": round(total_time, 1),
    }

    with report_file.open("w", encoding="utf-8") as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2)

    print(f"\n  REPORT SAVED: {report_file}")
    print(f"  Total evaluation time: {total_time:.0f}s ({total_time/60:.1f}min)")
    print(f"  Avg per query: {total_time/max(total_in_scope,1):.1f}s")
    print(f"{'═'*100}")


if __name__ == "__main__":
    run_evaluation()
