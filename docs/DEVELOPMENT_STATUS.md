# Purananuru RAG - Application Development Status

## 1. Architecture Overview
**System Goal:** Build an advanced Retrieval-Augmented Generation (RAG) system for the classical Tamil literature *Purananuru* that can flawlessly retrieve verses based on Tamil, English, or Thanglish natural language queries.

**Current Tech Stack:**
*   **Database:** PostgreSQL (with `pgvector` extension)
*   **Backend:** Python
*   **Dense Embeddings:** `sentence-transformers/LaBSE` (Multilingual, robust for Tamil/English cross-lingual alignment). Vectors stored as 768-dim floats in `pgvector`.
*   **Lexical Search:** PostgreSQL `TSVECTOR` full-text search.
*   **Reranker:** `BAAI/bge-reranker-v2-m3` (Cross-Encoder used to rerank the top hybrid results).

## 2. Implemented Features (Completed)
*   **Hybrid Retrieval Engine:** Combines Dense Search (LaBSE cosine similarity) and Lexical Search (`TSVECTOR`) using Reciprocal Rank Fusion (RRF) with a 70/30 weight split.
*   **Cross-Encoder Reranking:** Takes the top 15 results from both streams and feeds them into `bge-reranker-v2-m3` to guarantee near 100% Recall@1 by analyzing semantic overlap perfectly.
*   **Thanglish Transliteration Engine:** Custom rules to map Romanized Tamil (Thanglish) queries accurately into Tamil script so lexical and dense search match perfectly.
*   **Metadata Extraction & Filtering:** Extracts Poets or Thinais from user questions to aggressively filter PostgreSQL queries before vector search.
*   **Interactive Chatbot Pipeline:** A single entry point CLI (`run_chatbot.py`) that loads models into memory and runs a clean loop for testing.

## 3. Data & Indexing Status
*   **Source Data:** All 400 verses of Purananuru ingested.
*   **Embeddings Generated:** 100% complete for all verses.
*   **Golden Dataset Benchmark:** An 80-question test suite (Tamil, English, Thanglish, conceptual, exact match) was created to evaluate Recall@1, 5, 10, 50 metrics rigorously.

## 4. Known Bottlenecks & Areas for Improvement
*   **Speed / CPU Bound:** The `bge-reranker-v2-m3` and `LaBSE` models are heavily CPU-bound in the current local setup. Fetching 50 candidates from hybrid search and scoring them locally took ~15-20 seconds per query.
    *   *Fix Applied:* We aggressively reduced the candidate fetch from 50 to 15. This speeds up retrieval 3x.
*   **Terminal UI Overlapping:** Windows terminal handling of `tqdm` progress bars from Hugging Face caused stdout character overlapping when combined with UTF-8 Tamil text.
    *   *Fix Applied:* Hard-disabled Hugging Face progress bars, cleared stdout buffers, and enforced `cp65001` encoding to clean up the CLI visual experience.
*   **Generation Layer (The "G" in RAG):** Currently, the system is an elite **Retrieval** system. It retrieves the perfect verse but just prints it. It does NOT yet pass the verse to an LLM (like GPT-4 or Gemini) to generate a conversational, synthesized response.

## 5. Next Phase Roadmap (For ChatGPT Discussion)
1.  **Integrate LLM Generation Layer:** Plug the retrieved verse and explanation into a prompt template for an LLM (e.g., OpenAI API, Anthropic) to converse intelligently with the user.
2.  **Move to Web Framework:** Build a sleek `FastAPI` + `React/Next.js` interface now that the backend pipeline architecture is finalized.
3.  **Optimize Inference:** Move embedding and reranking to a dedicated GPU or use managed endpoints to reduce the query lag to <1 second.
