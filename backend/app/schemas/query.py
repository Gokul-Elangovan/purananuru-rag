"""
Pydantic schemas for Purananuru RAG query and response models.
"""

from pydantic import BaseModel, Field, field_validator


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
