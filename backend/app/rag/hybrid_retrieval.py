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
DENSE_WEIGHT = 0.65
KEYWORD_WEIGHT = 0.30
FUZZY_WEIGHT = 0.05
RRF_K = 20
DENSE_CANDIDATES = 50
KEYWORD_CANDIDATES = 50
RERANK_TOP_N = 10   # Only rerank top 10, not all 50
MIN_SCORE_THRESHOLD = 0.05  # Reject pure noise/unrelated queries below this

# Stopwords stripped before lexical OR-fallback and fuzzy transliteration
LEXICAL_STOPWORDS = {
    # English function words & generic question framing
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "by", "for", "with", "from", "to", "of", "and", "or",
    "what", "why", "how", "who", "whom", "whose", "when", "where", "which",
    "this", "that", "these", "those", "does", "did", "do", "have", "has", "had",
    "will", "would", "could", "should", "can", "may", "might", "about", "into",
    "according", "between", "during", "after", "before", "under", "such", "than",
    "tell", "me", "give", "explain", "describe", "state", "say", "said", "show",
    "verse", "verses", "poem", "poems", "song", "songs", "poet", "king", "ruler",
    "purananuru", "sangam", "chapter", "primary", "focus", "subject", "matter",
    "ancient", "modern", "text", "work", "epic", "composed", "entirely", "stand",
    "meaning", "full", "bro", "refers", "classical", "concept", "used", "title",
    "belong", "belongs", "depicts", "continue", "exist", "despite", "reason",
    # Tamil question framing / colloquial particles
    "எது", "எந்த", "என்ன", "யார்", "யாரு", "எத்தனாவது", "ஏன்", "எப்படி", "யாது",
    "பாட்டு", "பாடல்", "பாடலில்", "பாட்டுல", "பாடல்கள்", "புறநானூறு", "பற்றி", "பத்தி",
    "சொல்ற", "சொல்றாங்க", "சொல்லும்", "சொல்லு", "இருக்கு", "உள்ளது", "மாதிரி", "தான்",
    "ஆனா", "இந்த", "அந்த", "ஒரு", "என்ற", "என", "அவர்", "இவர்",
    # Thanglish question particles
    "edhu", "ethu", "enna", "yaaru", "yaru", "epdi", "eppadi", "pathi", "paththi",
    "paatu", "pattu", "paadal", "paadalgal", "paadina", "solranga", "solra", "sollu",
    "soldrar", "sonna", "nu", "la", "il", "iruku", "irukku", "irundha", "dhaan",
}


def _is_tamil(text: str) -> bool:
    """Return True if text contains Tamil Unicode characters."""
    return bool(re.search(r'[\u0B80-\u0BFF]', text))


def _filter_content_tokens(words: list[str]) -> list[str]:
    """Keep meaningful domain/content tokens, dropping question framing stopwords."""
    out = []
    for w in words:
        lw = w.lower().strip()
        if len(lw) < 2 or lw in LEXICAL_STOPWORDS:
            continue
        if re.fullmatch(r"\d+", lw):
            continue
        out.append(w)
    return out


def _apply_poet_filter(stmt, poet: str):
    """Apply OCR- and space-tolerant poet/patron/title filtering."""
    if not poet:
        return stmt
    if "ஔவை" in poet or "ஒளவை" in poet:
        return stmt.where(
            or_(
                Verse.poet.ilike("%ஔவை%"),
                Verse.poet.ilike("%ஒளவை%"),
                Verse.patron.ilike("%ஔவை%"),
                Verse.patron.ilike("%ஒளவை%"),
                Verse.title.ilike("%ஔவை%"),
                Verse.title.ilike("%ஒளவை%"),
            )
        )
    variants = [poet]
    if "கிழார்" in poet:
        variants.append(poet.replace("கிழார்", "இழார்"))
    elif "இழார்" in poet:
        variants.append(poet.replace("இழார்", "கிழார்"))
    clauses = []
    for v in variants:
        clauses.extend([
            Verse.poet.ilike(f"%{v}%"),
            Verse.patron.ilike(f"%{v}%"),
            Verse.title.ilike(f"%{v}%"),
            Verse.explanation_tamil.ilike(f"%{v}%"),
        ])
    return stmt.where(or_(*clauses))


def _apply_thinai_filter(stmt, thinai: str):
    """Apply thinai filter matching dataset variants cleanly."""
    if not thinai:
        return stmt
    clauses = [Verse.thinai.ilike(f"%{thinai}%")]
    if len(thinai) >= 3:
        clauses.append(Verse.thinai.ilike(f"%{thinai[:3]}%"))
    if thinai == "வஞ்சி":
        clauses.append(Verse.thinai.ilike("%வல்சி%"))
    elif thinai == "நொச்":
        clauses.append(Verse.thinai.ilike("%நொட்சி%"))
    return stmt.where(or_(*clauses))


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
                stmt_f = s
                if poet:
                    stmt_f = _apply_poet_filter(stmt_f, poet)
                if thinai:
                    stmt_f = _apply_thinai_filter(stmt_f, thinai)
                s = stmt_f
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
                    stmt = _apply_poet_filter(stmt, poet)
                if thinai:
                    stmt = _apply_thinai_filter(stmt, thinai)
            return stmt

        content_words = _filter_content_tokens(search_term.split())

        def _execute_lexical(with_filters: bool = True):
            r = []
            # 1. Focused AND-phrase search using websearch_to_tsquery
            if content_words:
                focused_term = " ".join(content_words)
                try:
                    ts_query = func.websearch_to_tsquery("simple", focused_term)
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
                        ts_query = func.plainto_tsquery("simple", focused_term)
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

            # 2. Stopword-filtered OR fallback using meaningful content tokens only
            if not r and content_words:
                or_words = [w for w in content_words if len(w) >= 3][:12]
                if or_words:
                    or_query_str = " | ".join(or_words)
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
        is_thanglish: bool = False,
        script_type: str = "unknown",
    ) -> list[dict[str, Any]]:
        """
        Fuzzy character-sequence retrieval via PostgreSQL pg_trgm.
        Searches poet, patron, title, and glossary entries (phrase + modern_tamil) using word_similarity.
        Rescues misspelled poet names, patrons, titles, and noisy Thanglish queries.
        Supports cross-script fuzzy matching by transliterating Romanized names into Tamil script.
        """
        cleaned = normalize_text(query)
        if not cleaned:
            return []

        # 1. Direct Tamil tokens in query or transliterated_query
        full_text = f"{cleaned} {transliterated_query or ''}".strip()
        tamil_tokens = [
            t for t in re.findall(r"[\u0B80-\u0BFF]+", full_text)
            if len(t) >= 3 and t not in LEXICAL_STOPWORDS
        ]

        # 2. Convert candidate Latin entity/Thanglish words to Tamil script
        # Skip common English stopwords/words on pure English queries to avoid noisy transliteration.
        raw_latin = re.findall(r"[a-zA-Z]+", cleaned)
        latin_words = []
        for w in raw_latin:
            lw = w.lower()
            if len(lw) < 4 or lw in LEXICAL_STOPWORDS:
                continue
            if not is_thanglish and script_type == "latin":
                # For plain English queries, only transliterate capitalized proper nouns (poets/patrons/places)
                if w[0].isupper():
                    latin_words.append(w)
            else:
                latin_words.append(w)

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
                    stmt = _apply_poet_filter(stmt, poet)
                if thinai:
                    stmt = _apply_thinai_filter(stmt, thinai)

                stmt = stmt.order_by(best_sim.desc()).limit(limit)
                rows = self.db.execute(stmt).all()
                if not rows and (poet or thinai):
                    # Retry without strict metadata filter in case dataset poet/patron field is empty or OCR-shifted
                    stmt_unf = (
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
                        .order_by(best_sim.desc())
                        .limit(limit)
                    )
                    rows = self.db.execute(stmt_unf).all()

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

        # Also search glossary entries (both classical phrase and modern_tamil)
        for token in tokens[:4]:
            try:
                p_sim = func.coalesce(func.word_similarity(token, VerseGlossaryEntry.phrase), 0.0)
                m_sim = func.coalesce(func.word_similarity(token, VerseGlossaryEntry.modern_tamil), 0.0)
                g_sim = func.greatest(p_sim, m_sim).label("glossary_score")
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
                    .where(
                        or_(
                            func.word_similarity(token, VerseGlossaryEntry.phrase) > min_similarity + 0.1,
                            func.word_similarity(token, VerseGlossaryEntry.modern_tamil) > min_similarity + 0.1,
                        )
                    )
                )
                if poet:
                    stmt = _apply_poet_filter(stmt, poet)
                if thinai:
                    stmt = _apply_thinai_filter(stmt, thinai)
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
        is_thanglish: bool = False,
        verse_numbers: tuple[int, ...] | list[int] | None = None,
        is_out_of_scope: bool = False,
    ) -> list[dict[str, Any]]:
        if is_out_of_scope:
            logger.info(f"Relevance gate REJECTED out-of-scope domain query: '{query}'")
            return []

        target_verses: list[int] = list(verse_numbers) if verse_numbers else []
        if verse_number and verse_number not in target_verses:
            target_verses.insert(0, verse_number)

        normalized_query = normalize_text(query) or query
        lex_query = transliterated_query if transliterated_query else normalized_query
        if lexical_expansion:
            lex_query = f"{lex_query} {lexical_expansion}"

        hyde_text = None
        if not target_verses and not lexical_expansion and hasattr(self, "hyde_service") and self.hyde_service.should_expand(query, script_type=script_type):
            hyde_text = self.hyde_service.expand_query(query, script_type=script_type)

        # Ensure candidate pool is large enough to cover top_k requests
        dense_candidates = max(dense_candidates, top_k, 50)
        keyword_candidates = max(keyword_candidates, top_k, 50)

        t_start = time.time()

        # 1. Dual Dense Search (original normalized query + clean Tamil translit / HyDE if enabled)
        dense_query = f"{normalized_query} {hyde_text}".strip() if hyde_text else normalized_query
        dense_results = self.dense_search(dense_query, limit=dense_candidates, poet=poet, thinai=thinai)
        t_dense1 = time.time()
        logger.info(f"Dense pass 1 took {t_dense1 - t_start:.3f}s, got {len(dense_results)} results")

        if transliterated_query and transliterated_query != normalized_query and _is_tamil(transliterated_query):
            dense_results_translit = self.dense_search(transliterated_query, limit=dense_candidates, poet=poet, thinai=thinai)
            t_dense2 = time.time()
            logger.info(f"Dense pass 2 (Tamil translit) took {t_dense2 - t_dense1:.3f}s, got {len(dense_results_translit)} results")
            dense_dict = {r["verse_id"]: r for r in dense_results}
            for r in dense_results_translit:
                vid = r["verse_id"]
                if vid not in dense_dict or r["similarity"] > dense_dict[vid]["similarity"]:
                    dense_dict[vid] = r
            dense_results = list(dense_dict.values())

        # 2. Lexical Search (stopword-filtered)
        lexical_results = self.lexical_search(lex_query, limit=keyword_candidates, poet=poet, thinai=thinai)
        if lexical_expansion:
            exp_lexical = self.lexical_search(lexical_expansion, limit=20, poet=poet, thinai=thinai)
            if exp_lexical:
                lex_map = {r["verse_id"]: r for r in exp_lexical}
                for r in lexical_results:
                    vid = r["verse_id"]
                    if vid not in lex_map or r["lexical_score"] > lex_map[vid]["lexical_score"]:
                        lex_map[vid] = r
                lexical_results = sorted(lex_map.values(), key=lambda x: x["lexical_score"], reverse=True)[:keyword_candidates]
        t_lexical = time.time()
        logger.info(f"Lexical search took {t_lexical - t_start:.3f}s total, got {len(lexical_results)} results")

        # 3. Fuzzy Trigram Search (PostgreSQL pg_trgm)
        fuzzy_results = self.fuzzy_search(
            normalized_query,
            transliterated_query=transliterated_query,
            limit=20,
            poet=poet,
            thinai=thinai,
            is_thanglish=is_thanglish,
            script_type=script_type,
        )
        t_fuzzy = time.time()
        logger.info(f"Fuzzy search took {t_fuzzy - t_lexical:.3f}s total, got {len(fuzzy_results)} results")

        # --- RELEVANCE & TRUTHFULNESS GATE ---
        max_raw_sim = max((r["similarity"] for r in dense_results), default=0.0)
        has_lexical = len(lexical_results) > 0
        has_fuzzy = len(fuzzy_results) > 0
        min_gate_sim = 0.12 if (thinai or poet) else 0.25

        if not target_verses and not has_lexical and not has_fuzzy and max_raw_sim < min_gate_sim:
            logger.info(
                f"Relevance gate REJECTED query '{query}': max_raw_sim={max_raw_sim:.4f} < {min_gate_sim}, 0 lexical and 0 fuzzy matches."
            )
            return []

        # 4. Dynamic Intent-Based RRF Weighting
        has_tamil_translit = bool(transliterated_query and _is_tamil(transliterated_query))
        if script_type == "tamil" or _is_tamil(normalized_query):
            dense_weight, keyword_weight, fuzzy_weight = 0.40, 0.45, 0.15
        elif is_thanglish or has_tamil_translit:
            dense_weight, keyword_weight, fuzzy_weight = 0.25, 0.45, 0.30
        else:
            dense_weight, keyword_weight, fuzzy_weight = 0.65, 0.30, 0.05

        def rrf_norm(rank: int | None) -> float:
            if rank is None or rank <= 0:
                return 0.0
            return (RRF_K + 1.0) / (RRF_K + rank)

        # Normalize raw dense & lexical scores cleanly for UI transparency fields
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
                "fuzzy_rank": None,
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
                    "fuzzy_rank": None,
                    "norm_dense_score": 0.0,
                    "norm_lexical_score": lexical_scores.get(vid, 0.0),
                }

        for rank, r in enumerate(fuzzy_results, start=1):
            vid = r["verse_id"]
            f_score = float(r.get("fuzzy_score", 0.0))
            if vid in verse_details:
                verse_details[vid]["fuzzy_rank"] = rank
                verse_details[vid]["fuzzy_score"] = f_score
            else:
                verse_details[vid] = {
                    **r,
                    "similarity": 0.0,
                    "dense_rank": None,
                    "lexical_rank": None,
                    "fuzzy_rank": rank,
                    "norm_dense_score": 0.0,
                    "norm_lexical_score": 0.0,
                    "fuzzy_score": f_score,
                }

        # 5. Calibrated Reciprocal Rank Fusion + Metadata & Cross-Stream Agreement
        hybrid_scores: dict[int, float] = {}
        poet_variants = []
        if poet:
            poet_variants.append(poet.replace(" ", ""))
            if "கிழார்" in poet:
                poet_variants.append(poet.replace("கிழார்", "இழார்").replace(" ", ""))
            elif "இழார்" in poet:
                poet_variants.append(poet.replace("இழார்", "கிழார்").replace(" ", ""))

        for vid, details in verse_details.items():
            d_rank = details.get("dense_rank")
            l_rank = details.get("lexical_rank")
            f_rank = details.get("fuzzy_rank")

            raw_sim = max(0.0, float(details.get("similarity") or 0.0))
            sim_gate = min(1.0, max(0.0, (raw_sim - 0.10) / 0.45))
            d_rrf = rrf_norm(d_rank) * sim_gate
            l_rrf = rrf_norm(l_rank)
            f_rrf = rrf_norm(f_rank) * float(details.get("fuzzy_score") or 0.0)

            h_score = (dense_weight * d_rrf) + (keyword_weight * l_rrf) + (fuzzy_weight * f_rrf)

            # Cross-stream agreement bonus
            top10_streams = sum(1 for rk in (d_rank, l_rank, f_rank) if rk is not None and rk <= 10)
            top25_streams = sum(1 for rk in (d_rank, l_rank, f_rank) if rk is not None and rk <= 25)
            if top10_streams >= 2:
                h_score += 0.20
            elif top25_streams >= 2:
                h_score += 0.10

            # Metadata boost across poet, patron, title, and Tamil explanation
            if poet:
                haystack = " ".join(
                    str(details.get(fld) or "") for fld in ("poet", "patron", "title", "explanation_tamil")
                ).replace(" ", "")
                if any(pv in haystack for pv in poet_variants) or (
                    ("ஒளவை" in poet and "ஔவை" in haystack) or ("ஔவை" in poet and "ஒளவை" in haystack)
                ):
                    h_score += 0.25

            if thinai and details.get("thinai"):
                t_val = details["thinai"]
                if thinai in t_val or thinai[:3] in t_val or (thinai == "வஞ்சி" and "வல்சி" in t_val):
                    h_score += 0.15

            hybrid_scores[vid] = h_score
            details["hybrid_score"] = h_score

        # 6. Guarantee presence & top rank for explicitly requested verse number(s)
        for idx, vn in enumerate(target_verses):
            stmt = select(Verse).where(Verse.verse_number == vn)
            v_match = self.db.execute(stmt).scalars().first()
            if v_match:
                boost_score = 2.0 - (0.01 * idx)
                if v_match.id in verse_details:
                    verse_details[v_match.id]["hybrid_score"] = boost_score
                    hybrid_scores[v_match.id] = boost_score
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
                        "fuzzy_rank": None,
                        "norm_dense_score": 1.0,
                        "norm_lexical_score": 1.0,
                        "hybrid_score": boost_score,
                    }
                    verse_details[v_match.id] = v_entry
                    hybrid_scores[v_match.id] = boost_score

        sorted_vids = sorted(
            hybrid_scores.keys(),
            key=lambda vid: hybrid_scores[vid],
            reverse=True,
        )

        final_results = [verse_details[vid] for vid in sorted_vids[:50]]

        logger.info(
            f"Hybrid search query: '{query}' | dense: {len(dense_results)} | "
            f"lexical: {len(lexical_results)} | fuzzy: {len(fuzzy_results)} | total: {len(final_results)} | "
            f"poet: {poet} | thinai: {thinai} | verse_numbers: {target_verses}"
        )

        # Early exit: reject if best hybrid score is below threshold (garbage query)
        if not final_results or max(r.get('hybrid_score', 0) for r in final_results) < MIN_SCORE_THRESHOLD:
            logger.info(f"All hybrid scores below MIN_SCORE_THRESHOLD ({MIN_SCORE_THRESHOLD}). Returning empty.")
            return []

        # Cap reranking to RERANK_TOP_N candidates for speed if reranker is available
        if final_results and hasattr(self, 'reranker_service') and getattr(self.reranker_service, 'is_available', False):
            rerank_input = final_results[:RERANK_TOP_N]
            rest = final_results[RERANK_TOP_N:]
            rerank_query = transliterated_query if (is_thanglish and transliterated_query) else normalized_query
            t_rerank_start = time.time()
            reranked = self.reranker_service.rerank(rerank_query, rerank_input)
            logger.info(f"Reranking top {len(rerank_input)} took {time.time() - t_rerank_start:.3f}s")
            final_results = reranked + rest

        final_results = final_results[:top_k]

        top_hit = final_results[0] if final_results else None
        top_str = f"verse_number={top_hit['verse_number']} (score={top_hit.get('hybrid_score', 0):.4f})" if top_hit else "None"
        logger.info(f"Final top result after reranking: {top_str}")

        return final_results
