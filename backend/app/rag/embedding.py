from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/LaBSE"
EMBEDDING_DIMENSION = 768


class EmbeddingService:
    def __init__(self) -> None:
        self.model = SentenceTransformer(MODEL_NAME)

    def encode(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        return embeddings.tolist()