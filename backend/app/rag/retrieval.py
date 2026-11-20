from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Verse, VerseEmbedding
from app.rag.embedding import EmbeddingService, MODEL_NAME
from app.utils.text_normalizer import normalize_text
from app.utils.logger import get_logger

logger = get_logger(__name__)


EMBEDDING_TYPE = "verse"


class RetrievalService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.embedding_service = EmbeddingService()

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        clean_query = normalize_text(query) or query
        query_embedding = self.embedding_service.encode([clean_query])[0]

        distance = VerseEmbedding.embedding.cosine_distance(query_embedding)
        similarity = (1 - distance).label("similarity")

        statement = (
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
            .join(
                VerseEmbedding,
                VerseEmbedding.verse_id == Verse.id,
            )
            .where(
                VerseEmbedding.embedding_type == EMBEDDING_TYPE,
                VerseEmbedding.model_name == MODEL_NAME,
            )
            .order_by(distance)
            .limit(top_k)
        )

        logger.info(f"Dense search query: '{query}' | top_k: {top_k}")
        results = self.db.execute(statement).all()
        logger.info(f"Dense search returned {len(results)} candidates")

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
            for row in results
        ]