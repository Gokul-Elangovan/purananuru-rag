from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Verse, VerseEmbedding
from app.rag.embedding import EmbeddingService, MODEL_NAME


EMBEDDING_TYPE = "verse"


class RetrievalService:
    def __init__(self, db: Session) -> None:
        self.db = db
        self.embedding_service = EmbeddingService()

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        query_embedding = self.embedding_service.encode([query])[0]

        distance = VerseEmbedding.embedding.cosine_distance(query_embedding)
        similarity = (1 - distance).label("similarity")

        statement = (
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

        results = self.db.execute(statement).all()

        return [
            {
                "verse_id": row.id,
                "verse_number": row.verse_number,
                "title": row.title,
                "text_original": row.text_original,
                "explanation_tamil": row.explanation_tamil,
                "explanation_english": row.explanation_english,
                "thinai": row.thinai,
                "thurai": row.thurai,
                "similarity": float(row.similarity),
            }
            for row in results
        ]