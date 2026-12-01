"""
====================================================================================================
PURANANURU RAG - DENSE EMBEDDING SERVICE
====================================================================================================

PURPOSE:
    Generates dense vector representations for queries and verse chunks using SentenceTransformer models.
    Features graceful fallback when environment PyTorch DLL loading is constrained (e.g. Windows AppLocker).

EXECUTION ROLE:
    [Production Core Pipeline] - Dense vector generation component.

TECHNIQUES & ALGORITHMS:
    - BAAI/bge-m3 / LaBSE Multilingual SentenceTransformers: Maps Tamil, Thanglish, and English text into dense vectors.
    - Graceful Constrained Fallback: Bypasses PyTorch native DLL load blocks without crashing ASGI server.

HOW IT WORKS:
    1. Instantiates SentenceTransformer model during initialization inside try...except block.
    2. If PyTorch DLL load is blocked by environment policies, sets is_available=False and logs warning.
    3. encode() converts query text into normalized 768/1024-dim dense float vectors.

LOGGING & ERROR TRACING:
    Logs model loading status and DLL load constraints to app.log.
====================================================================================================
"""

from app.utils.logger import get_logger

logger = get_logger(__name__)


MODEL_NAME = "sentence-transformers/LaBSE"
EMBEDDING_DIMENSION = 768


class EmbeddingService:
    def __init__(self) -> None:
        self.model = None
        self.is_available = False

        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading dense embedding model: {MODEL_NAME}")
            try:
                # Prefer local cache first so offline/cached startups avoid 60s+ hub network timeouts.
                self.model = SentenceTransformer(MODEL_NAME, local_files_only=True)
            except Exception:
                self.model = SentenceTransformer(MODEL_NAME)
            self.is_available = True
            logger.info(f"Loaded embedding model successfully: {MODEL_NAME}")
        except Exception as exc:
            logger.warning(
                f"Could not load embedding model '{MODEL_NAME}': {exc}. "
                "Dense search will be disabled (lexical-only fallback)."
            )

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not self.is_available or self.model is None:
            logger.error("Embedding model is not available.")
            raise RuntimeError("Embedding model is not loaded.")

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return embeddings.tolist()
