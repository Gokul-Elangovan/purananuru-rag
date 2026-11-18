"""
====================================================================================================
PURANANURU RAG - CROSS-ENCODER RERANKER SERVICE
====================================================================================================

PURPOSE:
    Takes a user query and a list of candidate verses (retrieved by Hybrid Search) and re-scores
    them using a local Cross-Encoder semantic reranker model to find the absolute best match.

EXECUTION ROLE:
    [Production Core Pipeline] - Precision boosting phase of the RAG pipeline.

TECHNIQUES & ALGORITHMS:
    - BAAI/bge-reranker-v2-m3: A highly multilingual cross-encoder. It computes full cross-attention
      between the query and each candidate document, providing superior semantic matching compared
      to simple cosine similarity of dense vectors.

HOW IT WORKS:
    1. Instantiates CrossEncoder reranker on startup.
    2. rerank() takes the raw query and a list of top N candidates.
    3. Builds [query, candidate_text] pairs for the model.
    4. Computes semantic relevance scores.
    5. Returns the candidates re-sorted by their new scores in descending order.

LOGGING & ERROR TRACING:
    Logs model loading and reranking performance to app.log.
====================================================================================================
"""

import os
from typing import Any
from app.utils.logger import get_logger
from app.rag.text_builder import build_verse_embedding_text

logger = get_logger(__name__)

try:
    import torch
    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    CUDA_AVAILABLE = False

LOCAL_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


class RerankerService:
    def __init__(self, local_model_name: str = LOCAL_RERANKER_MODEL) -> None:
        self.local_model_name = local_model_name
        self.is_available = False
        self.local_model = None

        # To keep latency < 1s, heavy local Cross-Encoder (560M params) on CPU is disabled by default.
        # It takes ~120-180s on CPU. Enable via ENABLE_LOCAL_RERANKER=true or GPU.
        enable_env = os.getenv("ENABLE_LOCAL_RERANKER", "false").lower() in ("true", "1", "yes")

        if CUDA_AVAILABLE or enable_env:
            try:
                from sentence_transformers import CrossEncoder
                device = "cuda" if CUDA_AVAILABLE else "cpu"
                logger.info(f"Loading Cross-Encoder reranker '{self.local_model_name}' on {device}...")
                self.local_model = CrossEncoder(self.local_model_name, device=device)
                self.is_available = True
                logger.info("Local reranker loaded successfully.")
            except Exception as e:
                logger.error(f"Failed to load reranker: {e}. Reranking disabled.")
        else:
            logger.info(
                "Local Cross-Encoder reranker skipped on CPU to maintain sub-second response times (<1s). "
                "Hybrid score ranking (Dense + Lexical) will be used directly. "
                "Set ENABLE_LOCAL_RERANKER=true in .env to force-enable on CPU."
            )

    def rerank(self, query: str, candidates: list[Any]) -> list[Any]:
        """
        Re-scores candidate verses against query.
        If reranker is disabled (CPU mode for <1s latency), returns candidates in hybrid order.
        """
        if not candidates or not self.is_available or not self.local_model:
            return candidates

        try:
            # Truncate text pairs to avoid quadratic cross-attention slowdown
            documents = [build_verse_embedding_text(verse)[:400] for verse in candidates]
            pairs = [[query, doc] for doc in documents]

            scores = self.local_model.predict(pairs)

            if hasattr(scores, 'tolist'):
                scores = scores.tolist()
            elif isinstance(scores, (float, int)):
                scores = [float(scores)]

            scored_candidates = list(zip(candidates, scores))
            scored_candidates.sort(key=lambda x: x[1], reverse=True)

            return [verse for verse, score in scored_candidates]
        except Exception as e:
            logger.error(f"Error during reranking: {e}. Returning hybrid order.")
            return candidates
