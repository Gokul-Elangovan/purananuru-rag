"""
====================================================================================================
PURANANURU RAG - API ROUTER & ENDPOINTS
====================================================================================================

PURPOSE:
    Defines REST API endpoints for the Purananuru RAG service:
    - POST /api/query
    - GET  /api/dictionary
    - GET  /api/verses/{verse_number}
    - GET  /api/thinais

EXECUTION ROLE:
    [Production Core Pipeline] - API endpoint router handling HTTP request payload validation and response building.
====================================================================================================
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.rag.embedding import EmbeddingService
from app.rag.hybrid_retrieval import HybridRetrievalService
from app.rag.query_processing import QueryProcessor
from app.rag.reranker import RerankerService
from app.schemas.query import (
    QueryProcessedInfo,
    QueryRequest,
    QueryResponse,
    RetrievalInfo,
    VerseResultItem,
)
from app.services.catalog import get_verse_by_number, list_thinais, lookup_dictionary
from app.utils.logger import get_logger

logger = get_logger(__name__)

# Singletons — instantiated once at import/runtime, not per-request.
_query_processor = QueryProcessor()
_embedding_service: EmbeddingService | None = None
_reranker_service: RerankerService | None = None


def get_embedding_service() -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service


def get_reranker_service() -> RerankerService:
    global _reranker_service
    if _reranker_service is None:
        _reranker_service = RerankerService()
    return _reranker_service


router = APIRouter()


@router.post("/query", response_model=QueryResponse, status_code=status.HTTP_200_OK)
def query_rag(
    request: QueryRequest,
    db: Session = Depends(get_db),
) -> QueryResponse:
    """
    Query API V1: Process incoming user query, execute Hybrid Retrieval,
    and return candidate verses with similarity and hybrid scores.
    """
    try:
        processed = _query_processor.process(request.query)
        effective_thinai = request.thinai.strip() if (request.thinai and request.thinai.strip()) else processed.extracted_thinai

        retrieval_service = HybridRetrievalService(
            db,
            embedding_service=get_embedding_service(),
            reranker_service=get_reranker_service(),
        )
        candidates = retrieval_service.search(
            query=processed.normalized_query,
            transliterated_query=processed.transliterated_query,
            script_type=processed.script,
            top_k=request.top_k,
            poet=processed.extracted_author,
            thinai=effective_thinai,
            verse_number=processed.extracted_verse_number,
            lexical_expansion=processed.lexical_expansion,
            is_thanglish=processed.is_thanglish,
            verse_numbers=processed.extracted_verse_numbers,
            is_out_of_scope=processed.is_out_of_scope_domain,
        )

        return QueryResponse(
            query=QueryProcessedInfo(
                original=processed.original_query,
                normalized=processed.normalized_query,
                script=processed.script,
                is_thanglish=processed.is_thanglish,
                transliterated=processed.transliterated_query,
                extracted_author=processed.extracted_author,
                extracted_thinai=effective_thinai,
                extracted_verse_number=processed.extracted_verse_number,
                extracted_verse_numbers=list(processed.extracted_verse_numbers),
                is_out_of_scope=processed.is_out_of_scope_domain,
            ),
            retrieval=RetrievalInfo(
                method="hybrid",
                candidate_count=len(candidates),
            ),
            results=[VerseResultItem(**item) for item in candidates],
        )
    except ValueError as e:
        logger.warning(f"Invalid query request: {e}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        )
    except Exception as e:
        logger.exception("Unexpected internal error during query processing.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error occurred while processing query.",
        )


@router.get("/dictionary", status_code=status.HTTP_200_OK)
def search_dictionary(
    q: str = Query(..., min_length=1, max_length=200, description="Tamil, Thanglish, or English word/phrase"),
    limit: int = Query(20, ge=1, le=50),
    db: Session = Depends(get_db),
) -> dict:
    """Look up Sangam Tamil word-by-word glossary entries."""
    try:
        entries = lookup_dictionary(
            db,
            q,
            limit=limit,
            transliterator=_query_processor.transliteration_service,
        )
        return {"query": q, "count": len(entries), "entries": entries}
    except Exception:
        logger.exception("Dictionary lookup failed.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Dictionary lookup error.",
        )


@router.get("/verses/{verse_number}", status_code=status.HTTP_200_OK)
def get_verse(verse_number: int, db: Session = Depends(get_db)) -> dict:
    """Retrieve a single Purananuru verse and its word-by-word glossary by verse number (1..400)."""
    if verse_number < 1 or verse_number > 400:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Verse number must be between 1 and 400.")
    verse = get_verse_by_number(db, verse_number)
    if verse is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Verse {verse_number} not found.")
    return verse


@router.get("/thinais", status_code=status.HTTP_200_OK)
def get_thinais(db: Session = Depends(get_db)) -> dict:
    """List canonical Sangam Puram thinai filters and their corpus verse counts."""
    return {"thinais": list_thinais(db)}
