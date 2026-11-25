"""
====================================================================================================
PURANANURU RAG - API ROUTER & ENDPOINTS
====================================================================================================

PURPOSE:
    Defines REST API endpoints and Pydantic schemas for the Purananuru RAG service (POST /api/query).

EXECUTION ROLE:
    [Production Core Pipeline] - API endpoint router handling HTTP request payload validation and response building.

TECHNIQUES & ALGORITHMS:
    - FastAPI APIRouter: Handles request routing and dependency injection of DB sessions.
    - Pydantic V2 Models & Field Validators: Ensures non-empty payload validation and type enforcement.

HOW IT WORKS:
    1. Validates POST /api/query JSON request body using QueryRequest model.
    2. Instantiates QueryProcessor to normalize, classify script, and transliterate Thanglish.
    3. Executes HybridRetrievalService.search() on effective query string.
    4. Constructs structured QueryResponse containing query metadata, retrieval info, and candidate verses.

LOGGING & ERROR TRACING:
    Logs request processing start, effective query used, candidate counts, and HTTP errors to app.log.
====================================================================================================
"""

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.database import get_db
from app.rag.hybrid_retrieval import HybridRetrievalService
from app.rag.query_processing import QueryProcessor
from app.rag.embedding import EmbeddingService
from app.rag.reranker import RerankerService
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


class QueryRequest(BaseModel):
    query: str = Field(..., description="User search query string.")

    @field_validator("query")
    @classmethod
    def query_must_not_be_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Query cannot be empty or whitespace-only.")
        return v


class QueryProcessedInfo(BaseModel):
    original: str
    normalized: str
    script: str
    is_thanglish: bool
    transliterated: str | None = None
    extracted_author: str | None = None
    extracted_thinai: str | None = None


class RetrievalInfo(BaseModel):
    method: str = "hybrid"
    candidate_count: int


class VerseResultItem(BaseModel):
    verse_id: int
    verse_number: int
    title: str
    poet: str | None = None
    text_original: str
    explanation_tamil: str
    explanation_english: str
    thinai: str | None = None
    thurai: str | None = None
    similarity: float
    dense_rank: int | None = None
    lexical_rank: int | None = None
    lexical_score: float | None = None
    norm_dense_score: float
    norm_lexical_score: float
    hybrid_score: float


class QueryResponse(BaseModel):
    query: QueryProcessedInfo
    retrieval: RetrievalInfo
    results: list[VerseResultItem]


@router.post("/query", response_model=QueryResponse, status_code=status.HTTP_200_OK)
def query_rag(
    request: QueryRequest,
    db: Session = Depends(get_db),
) -> QueryResponse:
    """
    Query API V1: Process incoming user query, execute Hybrid Retrieval V1,
    and return candidate verses with similarity and hybrid scores.
    """
    try:
        processor = _query_processor
        processed = processor.process(request.query)

        # Preserve original/normalized user query throughout retrieval and reranking
        retrieval_service = HybridRetrievalService(
            db,
            embedding_service=get_embedding_service(),
            reranker_service=get_reranker_service(),
        )
        candidates = retrieval_service.search(
            query=processed.normalized_query,
            transliterated_query=processed.transliterated_query,
            script_type=processed.script,
            top_k=50,
            poet=processed.extracted_author,
            thinai=processed.extracted_thinai,
            verse_number=processed.extracted_verse_number,
            lexical_expansion=processed.lexical_expansion,
        )

        return QueryResponse(
            query=QueryProcessedInfo(
                original=processed.original_query,
                normalized=processed.normalized_query,
                script=processed.script,
                is_thanglish=processed.is_thanglish,
                transliterated=processed.transliterated_query,
                extracted_author=processed.extracted_author,
                extracted_thinai=processed.extracted_thinai,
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
