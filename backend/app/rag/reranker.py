"""
====================================================================================================
PURANANURU RAG - CROSS-ENCODER RERANKER SERVICE
====================================================================================================

PURPOSE:
    Takes a user query and a list of candidate verses (retrieved by Hybrid Search) and re-scores
    them using a Cross-Encoder semantic reranker model to find the absolute best match for Rank #1.

EXECUTION ROLE:
    [Production Core Pipeline] - Precision boosting phase of the RAG pipeline.

TECHNIQUES & ALGORITHMS:
    - BAAI/bge-reranker-v2-m3: A highly multilingual cross-encoder. It computes full cross-attention
      between the query and each candidate document, providing superior semantic matching compared
      to simple cosine similarity of dense vectors.

HOW IT WORKS:
    1. Instantiates FlagModel reranker on startup.
    2. rerank() takes the raw query and a list of top N candidates.
    3. Builds [query, candidate_text] pairs for the model.
    4. Computes semantic relevance scores.
    5. Returns the candidates re-sorted by their new scores in descending order.

LOGGING & ERROR TRACING:
    Logs model loading and reranking performance to app.log.
====================================================================================================
"""

import os
import requests
from typing import Any
from app.utils.logger import get_logger
from app.rag.text_builder import build_verse_embedding_text

logger = get_logger(__name__)

try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError as e:
    logger.error(f"Failed to import CrossEncoder: {e}")
    CROSS_ENCODER_AVAILABLE = False

LOCAL_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
JINA_MODEL = "jina-reranker-v3.5"

class RerankerService:
    def __init__(self, local_model_name: str = LOCAL_RERANKER_MODEL) -> None:
        self.local_model_name = local_model_name
        self.is_local_available = CROSS_ENCODER_AVAILABLE
        self.local_model = None
        self.jina_api_key = os.getenv("JINA_API_KEY")

        if self.jina_api_key:
            logger.info(f"JINA_API_KEY detected. Will use {JINA_MODEL} via API for fast reranking.")
        else:
            logger.info("No JINA_API_KEY detected. Will rely solely on local fallback.")

        # Always initialize local fallback if available, just in case
        if self.is_local_available:
            try:
                logger.info(f"Loading local Cross-Encoder fallback: {self.local_model_name}")
                self.local_model = CrossEncoder(self.local_model_name)
                logger.info(f"Loaded local reranker fallback successfully.")
            except Exception as e:
                logger.error(f"Failed to load local Reranker fallback: {e}")
                self.is_local_available = False

    def _rerank_jina(self, query: str, candidates: list[Any], documents: list[str]) -> list[Any]:
        import time
        url = "https://api.jina.ai/v1/rerank"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.jina_api_key}"
        }
        payload = {
            "model": JINA_MODEL,
            "query": query,
            "documents": documents,
            "top_n": len(documents)
        }

        max_retries = 20
        for attempt in range(max_retries):
            response = requests.post(url, headers=headers, json=payload, timeout=10)
            if response.status_code == 429:
                sleep_time = 15
                logger.warning(f"Jina API rate limit (429) hit. Sleeping for {sleep_time}s and retrying (Attempt {attempt+1}/{max_retries})...")
                time.sleep(sleep_time)
                continue

            response.raise_for_status()

            data = response.json()
            # Jina returns 'results' array sorted by relevance with 'index' corresponding to input
            sorted_candidates = []
            for result in data.get("results", []):
                original_index = result["index"]
                sorted_candidates.append(candidates[original_index])

            return sorted_candidates

        raise Exception("Max retries exceeded for Jina API due to rate limiting.")

    def _rerank_local(self, query: str, candidates: list[Any], documents: list[str]) -> list[Any]:
        if not self.is_local_available or not self.local_model:
            return candidates

        pairs = [[query, doc] for doc in documents]

        # Compute scores using CrossEncoder.predict()
        scores = self.local_model.predict(pairs)

        # If there's only 1 candidate, ensure scores is a list
        if isinstance(scores, float) or scores.ndim == 0:
            scores = [float(scores)]
        else:
            scores = scores.tolist()

        # Attach scores to candidates and sort
        scored_candidates = list(zip(candidates, scores))
        scored_candidates.sort(key=lambda x: x[1], reverse=True)

        return [verse for verse, score in scored_candidates]

    def rerank(self, query: str, candidates: list[Any]) -> list[Any]:
        """
        Re-scores a list of candidate verses against the query.
        """
        if not candidates:
            return candidates

        documents = [build_verse_embedding_text(verse) for verse in candidates]

        if self.jina_api_key:
            try:
                return self._rerank_jina(query, candidates, documents)
            except Exception as e:
                logger.error(f"Jina API reranking failed ({e}). Returning un-reranked candidates to avoid local model slowdown.")
                return candidates

        # Fallback to local only if no API key is provided
        try:
            return self._rerank_local(query, candidates, documents)
        except Exception as e:
            logger.error(f"Error during local reranking: {e}")
            return candidates
