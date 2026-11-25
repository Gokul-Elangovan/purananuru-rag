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
from sqlalchemy import func, select, or_
from sqlalchemy.orm import Session

from app.models import Verse, VerseEmbedding, VerseGlossaryEntry
from app.rag.embedding import EmbeddingService, MODEL_NAME
from app.rag.reranker import RerankerService
from app.rag.hyde import HyDEService
from app.rag.thanglish_transliteration import ThanglishTransliterationService
from app.utils.text_normalizer import normalize_text
from app.utils.logger import get_logger

logger = get_logger(__name__)


EMBEDDING_TYPE = "verse"
DENSE_WEIGHT = 0.7
KEYWORD_WEIGHT = 0.3
DENSE_CANDIDATES = 50
KEYWORD_CANDIDATES = 50
RERANK_TOP_N = 10   # Only rerank top 10, not all 50
MIN_SCORE_THRESHOLD = 0.05  # Reject pure noise/unrelated queries below this


def _is_tamil(text: str) -> bool:
    """Return True if text contains Tamil Unicode characters."""
    return bool(re.search(r'[\u0B80-\u0BFF]', text))


class HybridRetrievalService:
    def __init__(
        self,
        db: Session,
        embedding_service=None,
        reranker_service=None,
        hyde_service=None,
        transliteration_service=None,
    ) -> None:
        self.db = db
        self.embedding_service = embedding_service or EmbeddingService()
        self.reranker_service = reranker_service or RerankerService()
        self.hyde_service = hyde_service or HyDEService()
        self.transliteration_service = transliteration_service or ThanglishTransliterationService()

    def dense_search(self, query: str, limit: int = DENSE_CANDIDATES, poet: str = None, thinai: str = None) -> list[dict[str, Any]]:
        if not self.embedding_service.is_available:
            logger.info("Embedding service unavailable. Skipping dense search.")
            return []

        query_embedding = self.embedding_service.encode([query])[0]
        distance = VerseEmbedding.embedding.cosine_distance(query_embedding)

        similarity = (1 - distance).label("similarity")

        def _build_stmt(with_filters: bool = True):
            s = (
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
            if with_filters:
                if poet:
                    if "ஔவை" in poet or "ஒளவை" in poet:
                        s = s.where(or_(Verse.poet.ilike("%ஔவை%"), Verse.poet.ilike("%ஒளவை%"), Verse.patron.ilike("%ஔவை%"), Verse.patron.ilike("%ஒளவை%")))
                    else:
                        s = s.where(or_(Verse.poet.ilike(f"%{poet}%"), Verse.patron.ilike(f"%{poet}%")))
                if thinai:
                    s = s.where(or_(Verse.thinai.ilike(f"%{thinai}%"), Verse.thinai.ilike(f"%{thinai[:3]}%")))
            return s.order_by(distance).limit(limit)

        stmt = _build_stmt(with_filters=True)
        rows = self.db.execute(stmt).all()
        # Fallback to unfiltered if strict filter returned 0 rows
        if not rows and (poet or thinai):
            logger.info("Filtered dense search returned 0 rows; falling back to unfiltered dense search.")
            stmt = _build_stmt(with_filters=False)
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

        def apply_filters(stmt, with_filters: bool = True):
            if with_filters:
                if poet:
                    if "ஔவை" in poet or "ஒளவை" in poet:
                        stmt = stmt.where(or_(Verse.poet.ilike("%ஔவை%"), Verse.poet.ilike("%ஒளவை%"), Verse.patron.ilike("%ஔவை%"), Verse.patron.ilike("%ஒளவை%")))
                    else:
                        stmt = stmt.where(or_(Verse.poet.ilike(f"%{poet}%"), Verse.patron.ilike(f"%{poet}%")))
                if thinai:
                    stmt = stmt.where(or_(Verse.thinai.ilike(f"%{thinai}%"), Verse.thinai.ilike(f"%{thinai[:3]}%")))
            return stmt

        def _execute_lexical(with_filters: bool = True):
            r = []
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
                stmt = apply_filters(stmt, with_filters).order_by(ts_rank.desc()).limit(limit)
                r = self.db.execute(stmt).all()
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
                    stmt = apply_filters(stmt, with_filters).order_by(ts_rank.desc()).limit(limit)
                    r = self.db.execute(stmt).all()
                except Exception as err2:
                    self.db.rollback()
                    logger.warning(f"Plain TSVECTOR fallback failed ({err2}).")

            if not r and len(search_term.split()) > 1:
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
                        or_stmt = apply_filters(or_stmt, with_filters).order_by(or_ts_rank.desc()).limit(limit)
                        r = self.db.execute(or_stmt).all()
                    except Exception as ex:
                        self.db.rollback()
                        logger.warning(f"Lexical OR fallback failed ({ex}).")
            return r

        rows = _execute_lexical(with_filters=True)
        # Fallback to unfiltered if strict filter returned 0 rows
        if not rows and (poet or thinai):
            logger.info("Filtered lexical search returned 0 rows; falling back to unfiltered lexical search.")
            rows = _execute_lexical(with_filters=False)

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

    def fuzzy_search(
        self,
        query: str,
        transliterated_query: str = None,
        limit: int = 15,
        poet: str = None,
        thinai: str = None,
        min_similarity: float = 0.35,
    ) -> list[dict[str, Any]]:
        """
        Fuzzy character-sequence retrieval via PostgreSQL pg_trgm.
        Searches poet, patron, title, and glossary entries (phrase) using word_similarity.
        Rescues misspelled poet names, patrons, titles, and noisy Thanglish queries.
        Supports cross-script fuzzy matching by transliterating Romanized names into Tamil script.
        """
        cleaned = normalize_text(query)
        if not cleaned:
            return []

        # 1. Direct Tamil tokens in query or transliterated_query
        full_text = f"{cleaned} {transliterated_query or ''}".strip()
        tamil_tokens = [t for t in re.findall(r"[\u0B80-\u0BFF]+", full_text) if len(t) >= 3]

        # 2. Convert Latin words (poet/patron/title entities) to Tamil script
        STOPWORDS = {
            "what", "when", "where", "which", "who", "whom", "whose", "this", "that", "these", "those",
            "with", "from", "does", "have", "been", "were", "about", "according", "poet", "king", "ruler",
            "song", "verse", "poem", "describe", "explain", "depict", "counsel", "characterize", "state",
            "main", "idea", "praise", "reason", "context", "pathina", "pathin", "pathu", "enna", "solli",
            "show", "tell", "much", "many", "such", "than", "will", "would", "could", "should", "their",
            "after", "before", "during", "between", "both", "each", "under", "while", "world", "human"
        }
        latin_words = [w for w in re.findall(r"[a-zA-Z]+", cleaned) if len(w) >= 4 and w.lower() not in STOPWORDS]
        translit_tokens = []
        if latin_words and hasattr(self, "transliteration_service"):
            for w in latin_words[:8]:
                tr = self.transliteration_service.transliterate(w)
                if tr and re.search(r"[\u0B80-\u0BFF]", tr):
                    translit_tokens.append(tr)

        tokens = list(dict.fromkeys(tamil_tokens + translit_tokens))[:10]
        if not tokens:
            return []

        candidates: dict[int, dict[str, Any]] = {}

        # Search against verses (poet, patron, title)
        for token in tokens:
            try:
                poet_sim = func.coalesce(func.word_similarity(token, Verse.poet), 0.0)
                patron_sim = func.coalesce(func.word_similarity(token, Verse.patron), 0.0)
                title_sim = func.coalesce(func.word_similarity(token, Verse.title), 0.0)
                best_sim = func.greatest(poet_sim, patron_sim, title_sim).label("fuzzy_score")

                stmt = (
                    select(
                        Verse.id,
                        Verse.verse_number,
                        Verse.title,
                        Verse.poet,
                        Verse.patron,
                        Verse.text_original,
                        Verse.explanation_tamil,
                        Verse.explanation_english,
                        Verse.thinai,
                        Verse.thurai,
                        best_sim,
                    )
                    .where(
                        or_(
                            func.word_similarity(token, Verse.poet) > min_similarity,
                            func.word_similarity(token, Verse.patron) > min_similarity,
                            func.word_similarity(token, Verse.title) > min_similarity,
                        )
                    )
                )

                if poet:
                    if "ஔவை" in poet or "ஒளவை" in poet:
                        stmt = stmt.where(or_(Verse.poet.ilike("%ஔவை%"), Verse.poet.ilike("%ஒளவை%"), Verse.patron.ilike("%ஔவை%"), Verse.patron.ilike("%ஒளவை%")))
                    else:
                        stmt = stmt.where(or_(Verse.poet.ilike(f"%{poet}%"), Verse.patron.ilike(f"%{poet}%")))
                if thinai:
                    stmt = stmt.where(or_(Verse.thinai.ilike(f"%{thinai}%"), Verse.thinai.ilike(f"%{thinai[:3]}%")))

                stmt = stmt.order_by(best_sim.desc()).limit(limit)
                rows = self.db.execute(stmt).all()

                for row in rows:
                    vid = row.id
                    score = float(row.fuzzy_score)
                    if vid not in candidates or score > candidates[vid]["fuzzy_score"]:
                        candidates[vid] = {
                            "verse_id": row.id,
                            "verse_number": row.verse_number,
                            "title": row.title,
                            "poet": row.poet,
                            "patron": row.patron,
                            "text_original": row.text_original,
                            "explanation_tamil": row.explanation_tamil,
                            "explanation_english": row.explanation_english,
                            "thinai": row.thinai,
                            "thurai": row.thurai,
                            "fuzzy_score": score,
                        }
            except Exception as err:
                self.db.rollback()
                logger.warning(f"Fuzzy search query failed on token '{token}': {err}")

        # Also search glossary entries
        for token in tokens[:3]:
            try:
                g_sim = func.coalesce(func.word_similarity(token, VerseGlossaryEntry.phrase), 0.0).label("glossary_score")
                stmt = (
                    select(
                        Verse.id,
                        Verse.verse_number,
                        Verse.title,
                        Verse.poet,
                        Verse.patron,
                        Verse.text_original,
                        Verse.explanation_tamil,
                        Verse.explanation_english,
                        Verse.thinai,
                        Verse.thurai,
                        g_sim,
                    )
                    .join(Verse, VerseGlossaryEntry.verse_id == Verse.id)
                    .where(func.word_similarity(token, VerseGlossaryEntry.phrase) > min_similarity + 0.1)
                )
                if poet:
                    stmt = stmt.where(Verse.poet.ilike(f"%{poet}%"))
                if thinai:
                    stmt = stmt.where(Verse.thinai.ilike(f"%{thinai}%"))
                stmt = stmt.order_by(g_sim.desc()).limit(limit)
                rows = self.db.execute(stmt).all()
                for row in rows:
                    vid = row.id
                    score = float(row.glossary_score)
                    if vid not in candidates or score > candidates[vid]["fuzzy_score"]:
                        candidates[vid] = {
                            "verse_id": row.id,
                            "verse_number": row.verse_number,
                            "title": row.title,
                            "poet": row.poet,
                            "patron": row.patron,
                            "text_original": row.text_original,
                            "explanation_tamil": row.explanation_tamil,
                            "explanation_english": row.explanation_english,
                            "thinai": row.thinai,
                            "thurai": row.thurai,
                            "fuzzy_score": score,
                        }
            except Exception as err:
                self.db.rollback()
                logger.warning(f"Fuzzy glossary search query failed on token '{token}': {err}")

        return sorted(candidates.values(), key=lambda x: x["fuzzy_score"], reverse=True)[:limit]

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
        lexical_expansion: str = None,
    ) -> list[dict[str, Any]]:
        normalized_query = normalize_text(query) or query
        lex_query = transliterated_query if transliterated_query else normalized_query
        if lexical_expansion:
            lex_query = f"{lex_query} {lexical_expansion}"
        elif hasattr(self, "hyde_service") and self.hyde_service.should_expand(query, script_type=script_type):
            hyde_expansion = self.hyde_service.expand_query(query, script_type=script_type)
            if hyde_expansion:
                lex_query = f"{lex_query} {hyde_expansion}"

        # Ensure candidate pool is large enough to cover top_k requests
        dense_candidates = max(dense_candidates, top_k, 50)
        keyword_candidates = max(keyword_candidates, top_k, 50)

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

        # 3. Fuzzy Trigram Search (PostgreSQL pg_trgm) with cross-script transliteration
        fuzzy_results = self.fuzzy_search(
            normalized_query,
            transliterated_query=transliterated_query,
            limit=15,
            poet=poet,
            thinai=thinai,
        )
        t_fuzzy = time.time()
        logger.info(f"Fuzzy search took {t_fuzzy - t_lexical:.3f}s total, got {len(fuzzy_results)} results")

        # --- RELEVANCE & TRUTHFULNESS GATE ---
        # Prevent hallucinated/random matches for meaningless or out-of-domain queries
        max_raw_sim = max((r["similarity"] for r in dense_results), default=0.0)
        has_lexical = len(lexical_results) > 0
        has_fuzzy = len(fuzzy_results) > 0

        # Reject pure noise / out-of-domain if no lexical matches, no fuzzy matches, and sub-threshold similarity
        if not verse_number and not has_lexical and not has_fuzzy and max_raw_sim < 0.18:
            logger.info(
                f"Relevance gate REJECTED query '{query}': max_raw_sim={max_raw_sim:.4f} < 0.18, 0 lexical and 0 fuzzy matches."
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

        # 4. Relative Min-Max Normalize Scores
        dense_scores: dict[int, float] = {}
        if dense_results:
            max_d = max(r["similarity"] for r in dense_results)
            min_d = min(r["similarity"] for r in dense_results)
            diff_d = max_d - min_d
            for r in dense_results:
                vid = r["verse_id"]
                dense_scores[vid] = (r["similarity"] - min_d) / diff_d if diff_d > 0 else (1.0 if max_d > 0 else 0.0)

        lexical_scores: dict[int, float] = {}
        if lexical_results:
            max_l = max(r["lexical_score"] for r in lexical_results)
            min_l = min(r["lexical_score"] for r in lexical_results)
            diff_l = max_l - min_l
            for r in lexical_results:
                vid = r["verse_id"]
                lexical_scores[vid] = (r["lexical_score"] - min_l) / diff_l if diff_l > 0 else (1.0 if max_l > 0 else 0.0)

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
            # Metadata boost for matching poet or thinai
            if poet and details.get("poet"):
                poet_clean = poet.replace(" ", "")
                c_poet = details["poet"].replace(" ", "")
                if poet_clean in c_poet or ("ஒளவை" in poet and "ஔவை" in c_poet) or ("ஔவை" in poet and "ஒளவை" in c_poet):
                    h_score += 0.25
            if thinai and details.get("thinai"):
                if thinai in details["thinai"] or thinai[:3] in details["thinai"]:
                    h_score += 0.20

            # Dual-stream agreement bonus (dense vector + lexical search agree)
            d_rank = details.get("dense_rank")
            l_rank = details.get("lexical_rank")
            if d_rank is not None and l_rank is not None:
                if d_rank <= 10 and l_rank <= 10:
                    h_score += 0.35  # High-confidence cross-stream agreement
                elif d_rank <= 25 and l_rank <= 25:
                    h_score += 0.15

            hybrid_scores[vid] = h_score
            details["hybrid_score"] = h_score

        # Integrate fuzzy candidates into verse_details & hybrid_scores
        for r in fuzzy_results:
            vid = r["verse_id"]
            f_score = r.get("fuzzy_score", 0.0)
            if vid in verse_details:
                verse_details[vid]["fuzzy_score"] = f_score
                # Add calibrated bonus for fuzzy character agreement
                boosted = hybrid_scores.get(vid, 0.0) + (0.35 * f_score)
                hybrid_scores[vid] = boosted
                verse_details[vid]["hybrid_score"] = boosted
            else:
                base_fuzzy_score = 0.65 * f_score
                verse_details[vid] = {
                    **r,
                    "similarity": 0.0,
                    "dense_rank": None,
                    "lexical_rank": None,
                    "norm_dense_score": 0.0,
                    "norm_lexical_score": 0.0,
                    "fuzzy_score": f_score,
                    "hybrid_score": base_fuzzy_score,
                }
                hybrid_scores[vid] = base_fuzzy_score

        # If an explicit verse number was requested, guarantee its presence and boost its score to Rank 1
        if verse_number:
            stmt = select(Verse).where(Verse.verse_number == verse_number)
            v_match = self.db.execute(stmt).scalars().first()
            if v_match:
                if v_match.id in verse_details:
                    verse_details[v_match.id]["hybrid_score"] = 2.0
                    hybrid_scores[v_match.id] = 2.0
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
                        "hybrid_score": 2.0,
                    }
                    verse_details[v_match.id] = v_entry
                    hybrid_scores[v_match.id] = 2.0

        sorted_vids = sorted(
            hybrid_scores.keys(),
            key=lambda vid: hybrid_scores[vid],
            reverse=True,
        )

        final_results = [verse_details[vid] for vid in sorted_vids[:50]]

        logger.info(
            f"Hybrid search query: '{query}' | dense: {len(dense_results)} | "
            f"lexical: {len(lexical_results)} | total: {len(final_results)} | poet: {poet} | thinai: {thinai} | verse_number: {verse_number}"
        )

        # Early exit: reject if best hybrid score is below threshold (garbage query)
        if not final_results or max(r.get('hybrid_score', 0) for r in final_results) < MIN_SCORE_THRESHOLD:
            logger.info(f"All hybrid scores below MIN_SCORE_THRESHOLD ({MIN_SCORE_THRESHOLD}). Returning empty.")
            return []

        # Cap reranking to RERANK_TOP_N candidates for speed if reranker is available
        if final_results and hasattr(self, 'reranker_service') and getattr(self.reranker_service, 'is_available', False):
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
