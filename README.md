# Purananuru RAG — AI-Powered Classical Tamil Literature Search

> **யாதும் ஊரே யாவரும் கேளிர்** — *"Every town is my own; every person is my kin."*  
> — Kaniyan Pungundranar, Purananuru 192

Production-grade Retrieval-Augmented Generation (RAG) platform tailored for classical Tamil Sangam literature (**Purananuru**). The system combines LaBSE vector embeddings (pgvector) with PostgreSQL full-text keyword search (`TSVECTOR` + `GIN` index) using a normalized score fusion strategy (0.7 Dense + 0.3 Lexical). Answers queries in **Tamil, English, and Thanglish** — responding in the same language you ask.

---

## 🎬 Demo Video

[![Watch the Demo](https://img.youtube.com/vi/YOUR_VIDEO_ID/maxresdefault.jpg)](https://www.youtube.com/watch?v=YOUR_VIDEO_ID)

> 🔗 **[▶ Watch on YouTube](https://www.youtube.com/watch?v=YOUR_VIDEO_ID)** — Tamil / English / Thanglish queries, hybrid retrieval, AI responses

<!-- 
  TODO: Replace YOUR_VIDEO_ID with the actual YouTube video ID after uploading.
  Example: If URL is https://www.youtube.com/watch?v=abc123XYZ  →  use abc123XYZ
-->

---

## 🏛️ Project Architecture Overview

```text
User Query (Tamil / English / Thanglish)
                      │
                      ▼
            ┌──────────────────┐
            │ Query Processor  │
            │ Unicode + Script │
            └─────────┬────────┘
                      │
           ┌──────────┴──────────┐
           ▼                     ▼
┌──────────────────┐  ┌──────────────────┐
│  Dense Retrieval │  │ Lexical Retrieval│
│  LaBSE + Vector  │  │ TSVECTOR + GIN   │
│  (Top 50 Pool)   │  │ (Top 50 Pool)    │
└──────────┬───────┘  └──────────┬───────┘
           │                     │
           └──────────┬──────────┘
                      ▼
            ┌──────────────────┐
            │   Score Fusion   │
            │ 0.7 Dense + 0.3  │
            │  Lexical MinMax  │
            └─────────┬────────┘
                      │
                      ▼
            ┌──────────────────┐
            │ Top-K Verses Out │
            └──────────────────┘
```

---

## 📂 Directory & File Structure

```text
purananuru-rag/
├── backend/
│   ├── app/
│   │   ├── models/           # SQLAlchemy ORM Models (Book, Verse, VerseEmbedding, VerseGlossaryEntry)
│   │   ├── rag/              # RAG Core (embedding, query_processing, retrieval, hybrid_retrieval)
│   │   ├── utils/            # Utilities (text_normalizer, logger)
│   │   ├── config.py         # App configuration & environment settings
│   │   ├── database.py       # Engine initialization & DB session factory
│   │   └── main.py           # Application entry point
│   ├── logs/                 # Persistent production log file (app.log)
│   ├── migrations/           # Alembic database migration scripts
│   ├── reports/              # Benchmark evaluation reports (retrieval_evaluation_report.json, etc.)
│   ├── scripts/              # Command-line utility & execution scripts
│   │   ├── analyze_dataset.py
│   │   ├── evaluate_hybrid_retrieval.py
│   │   ├── evaluate_retrieval.py
│   │   ├── generate_embeddings.py
│   │   ├── ingestion_dataset.py
│   │   ├── run_all_tests.py
│   │   ├── test_hybrid.py
│   │   └── test_retrieval.py
│   └── tests/                # Automated test suite (test_normalizer, test_query_processing, etc.)
├── data/                     # Golden dataset & benchmark evaluation questions
│   ├── Golden_Dataset.json
│   └── evaluation_questions.json
├── docs/                     # Canonical documentation
│   ├── ARCHITECTURE.md       # Full technical architecture & system specification
│   ├── DEVELOPMENT_STATUS.md # Current status, phase progression & roadmap
│   └── FILE_REGISTRY.md      # Detailed registry of all files & responsibilities
└── infrastructure/docker/    # Docker infrastructure
    └── docker-compose.yml    # PostgreSQL 16 + pgvector container configuration
```

---

## ⚡ Quick Start Guide

### 1. Prerequisites
- Python 3.10+
- Docker & Docker Compose

### 2. Environment Setup
```powershell
# Create and activate virtual environment
python -m venv backend/.venv
backend\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r backend/requirements.txt
```

### 3. Database Infrastructure
```powershell
# Start PostgreSQL container on port 5433
docker compose -f infrastructure/docker/docker-compose.yml up -d

# Run database migrations (Alembic)
cd backend
alembic upgrade head
cd ..
```

---

## 🚀 Execution Commands by Phase / Stage

| Stage / Phase | Description | Command |
|---|---|---|
| **Data Ingestion** | Ingest 400 verses & 9,597 glossary entries with NFC normalization | `backend/.venv/Scripts/python.exe backend/scripts/ingestion_dataset.py` |
| **Embeddings** | Generate 768-dim LaBSE vector embeddings | `backend/.venv/Scripts/python.exe backend/scripts/generate_embeddings.py` |
| **Dense Evaluation** | Benchmark Dense Retrieval V1 baseline | `backend/.venv/Scripts/python.exe backend/scripts/evaluate_retrieval.py` |
| **Hybrid Evaluation** | Benchmark Hybrid Retrieval V1 (0.7 Dense + 0.3 Lexical) | `backend/.venv/Scripts/python.exe backend/scripts/evaluate_hybrid_retrieval.py` |
| **Interactive Search** | Run interactive CLI query test | `backend/.venv/Scripts/python.exe backend/scripts/test_hybrid.py "யாதும் ஊரே"` |
| **Run All Tests** | Master test runner for all unit & integration tests | `backend/.venv/Scripts/python.exe backend/scripts/run_all_tests.py` |

---

## 📊 Evaluation Reports & Storage

- All evaluation benchmark outputs are automatically saved to `backend/reports/`:
  - `backend/reports/retrieval_evaluation_report.json`
  - `backend/reports/hybrid_retrieval_evaluation_report.json`

---

## 📝 Centralized Logging

All system events, database connections, query processing steps, and search candidate counts are logged with formatted timestamps to:
- Standard Console (`stdout`)
- `backend/logs/app.log`

---

## 🧪 Testing

To execute the entire automated unit and integration test suite:
```powershell
backend\.venv\Scripts\python.exe backend/scripts/run_all_tests.py
```

Test modules covered:
1. `backend/tests/test_normalizer.py`: Unicode NFC normalization, ZWNJ (`U+200C`) stripping, whitespace collapsing.
2. `backend/tests/test_query_processing.py`: Script classification, Thanglish detection heuristics, edge case query handling.
3. `backend/tests/test_models.py`: SQLAlchemy ORM model mappings and string representations.
4. `backend/tests/test_retrieval.py`: Dense and Hybrid retrieval pipeline integration tests against PostgreSQL.

---

## 📑 Documentation Links

- [Architecture Specification](docs/ARCHITECTURE.md)
- [Development Status & Roadmap](docs/DEVELOPMENT_STATUS.md)
- [File Registry & Directory Map](docs/FILE_REGISTRY.md)
