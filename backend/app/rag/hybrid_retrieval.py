"""
====================================================================================================
PURANANURU RAG - HYBRID RETRIEVAL SERVICE V2
====================================================================================================

PURPOSE:
    Combines dense vector search (LaBSE + pgvector cosine similarity) with PostgreSQL
    full-text search (TSVECTOR websearch + OR token fallback) using Reciprocal Rank Fusion (RRF),
    Cross-Encoder Reranking, and Metadata filtering.

EXECUTION ROLE:
    [Production Core Pipeline] - Primary candidate retrieval engine for Purananuru verses.
====================================================================================================
"""

import re
import functools
import hashlib
import time
from typing import Any
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Verse, VerseEmbedding
from app.rag.embedding import EmbeddingService, MODEL_NAME
from app.rag.reranker import RerankerService
from app.utils.text_normalizer import normalize_text
from app.utils.logger import get_logger

logger = get_logger(__name__)


EMBEDDING_TYPE = "verse"
DENSE_WEIGHT = 0.7
KEYWORD_WEIGHT = 0.3
DENSE_CANDIDATES = 15
KEYWORD_CANDIDATES = 15
RERANK_TOP_N = 10   # Only rerank top 10, not all 50
MIN_SCORE_THRESHOLD = 0.12  # Reject pure noise/unrelated queries below this


def _is_tamil(text: str) -> bool:
    """Return True if text contains Tamil Unicode characters."""
    return bool(re.search(r'[\u0B80-\u0BFF]', text))


class HybridRetrievalService:
    def __init__(self, db: Session, embedding_service=None, reranker_service=None) -> None:
        self.db = db
        self.embedding_service = embedding_service or EmbeddingService()
        self.reranker_service = reranker_service or RerankerService()

    def dense_search(self, query: str, limit: int = DENSE_CANDIDATES, poet: str = None, thinai: str = None) -> list[dict[str, Any]]:
        if not self.embedding_service.is_available:
            logger.info("Embedding service unavailable. Skipping dense search.")
            return []

        query_embedding = self.embedding_service.encode([query])[0]
        distance = VerseEmbedding.embedding.cosine_distance(query_embedding)

        similarity = (1 - distance).label("similarity")

        stmt = (
            select(
                Verse.id,
                Verse.verse_number,
                Verse.title,
                Verse.poet,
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
                "poet": row.poet,
                "text_original": row.text_original,
                "explanation_tamil": row.explanation_tamil,
                "explanation_english": row.explanation_english,
                "thinai": row.thinai,
                "thurai": row.thurai,
                "similarity": float(row.similarity),
            }
            for row in rows
        ]

    def lexical_search(self, query: str, limit: int = KEYWORD_CANDIDATES, poet: str = None, thinai: str = None) -> list[dict[str, Any]]:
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
                select(
                    Verse.id,
                    Verse.verse_number,
                    Verse.title,
                    Verse.poet,
                    Verse.text_original,
                    Verse.explanation_tamil,
                    Verse.explanation_english,
                    Verse.thinai,
                    Verse.thurai,
                    ts_rank,
                )
                .where(Verse.search_vector.op("@@")(ts_query))
            )
            stmt = apply_filters(stmt).order_by(ts_rank.desc()).limit(limit)
            rows = self.db.execute(stmt).all()
        except Exception as err:
            self.db.rollback()
            logger.warning(f"Websearch TSVECTOR query failed ({err}); trying plainto_tsquery.")
            try:
                ts_query = func.plainto_tsquery("simple", search_term)
                ts_rank = func.ts_rank_cd(Verse.search_vector, ts_query).label("rank")
                stmt = (
                    select(
                        Verse.id,
                        Verse.verse_number,
                        Verse.title,
                        Verse.poet,
                        Verse.text_original,
                        Verse.explanation_tamil,
                        Verse.explanation_english,
                        Verse.thinai,
                        Verse.thurai,
                        ts_rank,
                    )
                    .where(Verse.search_vector.op("@@")(ts_query))
                )
                stmt = apply_filters(stmt).order_by(ts_rank.desc()).limit(limit)
                rows = self.db.execute(stmt).all()
            except Exception as err2:
                self.db.rollback()
                logger.warning(f"Plain TSVECTOR fallback failed ({err2}).")
                return []

        if not rows and len(search_term.split()) > 1:
            words = [w for w in search_term.split() if len(w) > 1]
            if words:
                or_query_str = " | ".join(words)
                try:
                    or_ts_query = func.to_tsquery("simple", or_query_str)
                    or_ts_rank = func.ts_rank_cd(Verse.search_vector, or_ts_query).label("rank")

                    or_stmt = (
                        select(
                            Verse.id,
                            Verse.verse_number,
                            Verse.title,
                            Verse.poet,
                            Verse.text_original,
                            Verse.explanation_tamil,
                            Verse.explanation_english,
                            Verse.thinai,
                            Verse.thurai,
                            or_ts_rank,
                        )
                        .where(Verse.search_vector.op("@@")(or_ts_query))
                    )
                    or_stmt = apply_filters(or_stmt).order_by(or_ts_rank.desc()).limit(limit)
                    rows = self.db.execute(or_stmt).all()
                except Exception as ex:
                    self.db.rollback()
                    logger.warning(f"Lexical OR fallback failed ({ex}).")

        return [
            {
                "verse_id": row.id,
                "verse_number": row.verse_number,
                "title": row.title,
                "poet": row.poet,
                "text_original": row.text_original,
                "explanation_tamil": row.explanation_tamil,
                "explanation_english": row.explanation_english,
                "thinai": row.thinai,
                "thurai": row.thurai,
                "lexical_score": float(row.rank),
            }
            for row in rows
        ]

    def search(
        self,
        query: str,
        transliterated_query: str = None,
        script_type: str = "unknown",
        top_k: int = 5,
        dense_candidates: int = DENSE_CANDIDATES,
        keyword_candidates: int = KEYWORD_CANDIDATES,
        poet: str = None,
        thinai: str = None,
        verse_number: int = None,
    ) -> list[dict[str, Any]]:
        normalized_query = normalize_text(query) or query
        lex_query = transliterated_query if transliterated_query else normalized_query

        t_start = time.time()

        # 1. Dual Dense Search (max 2 passes)
        dense_results = self.dense_search(normalized_query, limit=dense_candidates, poet=poet, thinai=thinai)
        t_dense1 = time.time()
        logger.info(f"Dense pass 1 took {t_dense1 - t_start:.3f}s, got {len(dense_results)} results")

        # Only run transliterated dense pass if the transliterated text is actual Tamil script
        if transliterated_query and transliterated_query != normalized_query and _is_tamil(transliterated_query):
            dense_results_translit = self.dense_search(transliterated_query, limit=dense_candidates, poet=poet, thinai=thinai)
            t_dense2 = time.time()
            logger.info(f"Dense pass 2 (Tamil translit) took {t_dense2 - t_dense1:.3f}s, got {len(dense_results_translit)} results")
            # Deduplicate dense results, keeping the max similarity
            dense_dict = {r["verse_id"]: r for r in dense_results}
            for r in dense_results_translit:
                vid = r["verse_id"]
                if vid not in dense_dict or r["similarity"] > dense_dict[vid]["similarity"]:
                    dense_dict[vid] = r
            dense_results = list(dense_dict.values())

        # 2. Lexical Search
        lexical_results = self.lexical_search(lex_query, limit=keyword_candidates, poet=poet, thinai=thinai)
        t_lexical = time.time()
        logger.info(f"Lexical search took {t_lexical - t_start:.3f}s total, got {len(lexical_results)} results")

        # --- RELEVANCE & TRUTHFULNESS GATE ---
        # Prevent hallucinated/random matches for meaningless or out-of-domain queries
        max_raw_sim = max((r["similarity"] for r in dense_results), default=0.0)
        has_lexical = len(lexical_results) > 0

        # 1. Zero lexical matches and sub-threshold semantic similarity -> REJECT
        if not verse_number and not has_lexical and max_raw_sim < 0.28:
            logger.info(
                f"Relevance gate REJECTED query '{query}': max_raw_sim={max_raw_sim:.4f} < 0.28 and 0 lexical matches."
            )
            return []

        # 2. For English/Latin queries with no poet filter: trivial common-word lexical hit without semantic grounding -> REJECT
        if (
            not verse_number
            and script_type == "latin"
            and not _is_tamil(normalized_query)
            and not transliterated_query
            and not poet
            and not thinai
            and max_raw_sim < 0.28
        ):
            logger.info(
                f"Relevance gate REJECTED English noise query '{query}': max_raw_sim={max_raw_sim:.4f} < 0.28."
            )
            return []

        # 3. Dynamic Intent-Based Weighting
        # Tamil queries excel with lexical search. English/Thanglish rely heavily on Dense embeddings.
        if script_type == "tamil" or _is_tamil(normalized_query):
            dense_weight = 0.4
            keyword_weight = 0.6
        else:
            dense_weight = 0.85
            keyword_weight = 0.15

        # 4. Normalize Scores
        # Use absolute linear scaling between noise floor (0.22) and strong match (0.60)
        # to prevent min-max inflating noise queries to 1.0!
        dense_scores: dict[int, float] = {}
        for r in dense_results:
            vid = r["verse_id"]
            sim = r["similarity"]
            # Calibrated scaling: < 0.22 -> 0.0, >= 0.60 -> 1.0
            norm = max(0.0, min(1.0, (sim - 0.22) / (0.60 - 0.22)))
            dense_scores[vid] = norm

        lexical_scores: dict[int, float] = {}
        if lexical_results:
            max_l = max(r["lexical_score"] for r in lexical_results)
            for r in lexical_results:
                vid = r["verse_id"]
                lexical_scores[vid] = (r["lexical_score"] / max_l) if max_l > 0 else 0.0

        verse_details: dict[int, dict[str, Any]] = {}
        for rank, r in enumerate(sorted(dense_results, key=lambda x: x["similarity"], reverse=True), start=1):
            vid = r["verse_id"]
            verse_details[vid] = {
                **r,
                "dense_rank": rank,
                "lexical_rank": None,
                "norm_dense_score": dense_scores.get(vid, 0.0),
                "norm_lexical_score": 0.0,
            }

        for rank, r in enumerate(lexical_results, start=1):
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

        hybrid_scores: dict[int, float] = {}
        for vid, details in verse_details.items():
            h_score = (
                dense_weight * details["norm_dense_score"]
                + keyword_weight * details["norm_lexical_score"]
            )
            hybrid_scores[vid] = h_score
            details["hybrid_score"] = h_score

        # If an explicit verse number was requested, guarantee its presence and boost its score
        if verse_number:
            stmt = select(Verse).where(Verse.verse_number == verse_number)
            v_match = self.db.execute(stmt).scalars().first()
            if v_match:
                if v_match.id in verse_details:
                    verse_details[v_match.id]["hybrid_score"] = 1.0
                    hybrid_scores[v_match.id] = 1.0
                else:
                    v_entry = {
                        "verse_id": v_match.id,
                        "verse_number": v_match.verse_number,
                        "title": v_match.title,
                        "poet": v_match.poet,
                        "text_original": v_match.text_original,
                        "explanation_tamil": v_match.explanation_tamil,
                        "explanation_english": v_match.explanation_english,
                        "thinai": v_match.thinai,
                        "thurai": v_match.thurai,
                        "similarity": 1.0,
                        "dense_rank": 1,
                        "lexical_rank": 1,
                        "norm_dense_score": 1.0,
                        "norm_lexical_score": 1.0,
                        "hybrid_score": 1.0,
                    }
                    verse_details[v_match.id] = v_entry
                    hybrid_scores[v_match.id] = 1.0

        sorted_vids = sorted(
            hybrid_scores.keys(),
            key=lambda vid: hybrid_scores[vid],
            reverse=True,
        )

        final_results = [verse_details[vid] for vid in sorted_vids[:50]]

        logger.info(
            f"Hybrid search query: '{query}' | dense: {len(dense_results)} | "
            f"lexical: {len(lexical_results)} | total: {len(final_results)} | poet: {poet} | thinai: {thinai}"
        )

        # Early exit: reject if best hybrid score is below threshold (garbage query)
        if not final_results or max(r.get('hybrid_score', 0) for r in final_results) < MIN_SCORE_THRESHOLD:
            logger.info(f"All hybrid scores below MIN_SCORE_THRESHOLD ({MIN_SCORE_THRESHOLD}). Returning empty.")
            return []

        # Cap reranking to RERANK_TOP_N candidates for speed
        if final_results and hasattr(self, 'reranker_service'):
            rerank_input = final_results[:RERANK_TOP_N]
            rest = final_results[RERANK_TOP_N:]
            t_rerank_start = time.time()
            reranked = self.reranker_service.rerank(query, rerank_input)
            logger.info(f"Reranking top {len(rerank_input)} took {time.time() - t_rerank_start:.3f}s")
            final_results = reranked + rest

        final_results = final_results[:top_k]

        top_hit = final_results[0] if final_results else None
        top_str = f"verse_number={top_hit['verse_number']} (score={top_hit.get('hybrid_score', 0):.4f})" if top_hit else "None"
        logger.info(f"Final top result after reranking: {top_str}")

        return final_results
