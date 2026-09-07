# Purananuru RAG

A local-first, multilingual Retrieval-Augmented Generation (RAG) platform for classical Tamil literature, beginning with **Purananuru**.

## Project Status

🚧 Foundation setup in progress.

## Goals

- Tamil, English, and Thanglish query support
- Hybrid retrieval using PostgreSQL + pgvector + full-text search
- Local multilingual embeddings and reranking
- Grounded answers with auditable verse citations
- Local LLM inference through Ollama
- Evaluation against a curated golden dataset
- Production-oriented, maintainable architecture

## Planned Stack

- **Backend:** FastAPI, Python, SQLAlchemy
- **Database:** PostgreSQL 16 + pgvector
- **Embeddings:** SentenceTransformers / LaBSE (768 dimensions)
- **Reranker:** BAAI/bge-reranker-v2-m3
- **LLM:** Ollama with a local instruction model
- **Frontend:** Next.js / React
- **Infrastructure:** Docker Compose

## Repository Structure

```text
purananuru-rag/
├── backend/
├── frontend/
├── data/
│   ├── raw/
│   └── processed/
├── scripts/
├── docker/
├── docs/
└── .github/
    └── workflows/
```

## Development Principles

1. Keep source literature and generated artifacts separated.
2. Never commit secrets or local environment files.
3. Treat the curated corpus as versioned data with reproducible ingestion.
4. Keep retrieval and generation independently testable.
5. Require citation grounding for generated answers.
6. Validate changes with automated tests before merging.

## Documentation

Project requirements, architecture, workflow, implementation planning, and evaluation artifacts are maintained separately during development and will be consolidated into the repository documentation as the implementation progresses.

## License

License to be finalized before public release.
