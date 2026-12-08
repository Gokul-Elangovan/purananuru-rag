# 📜 Purananuru RAG — Classical Tamil Literature AI Search & Exploration

> **யாதும் ஊரே யாவரும் கேளிர்** — *"Every town is my own; every person is my kin."*  
> — கணியன் பூங்குன்றனார் (Kaniyan Poongundranar), புறநானூறு (Purananuru) 192

A production-grade **Retrieval-Augmented Generation (RAG)** platform engineered specifically for classical Sangam Tamil literature (**புறநானூறு - Purananuru**). 

The platform integrates **dense semantic vector retrieval (LaBSE + PostgreSQL pgvector)**, **lexical full-text search (`TSVECTOR` + `GIN` index)**, **cross-encoder reranking (`BAAI/bge-reranker-v2-m3`)**, and **language-adaptive streaming LLM generation (Sarvam AI & Claude Haiku)** to deliver historically grounded, citation-backed answers in **Tamil (தமிழ்), English, and Thanglish**.

<p align="center">
  <img src="./docs/screenshots/01-home-landing.png" alt="Purananuru RAG Home Screen — Classical Sangam Olai Suvadi Interface" width="100%" />
</p>
<p align="center">
  <a href="https://youtu.be/cZINcqHcPlY"><strong>▶ Watch Full Demo Walkthrough on YouTube</strong></a> · <a href="./docs/ARCHITECTURE.md"><strong>📖 Technical Architecture Guide</strong></a>
</p>

---

## 📑 Table of Contents

- [🖥️ Live Application Showcase](#-live-application-showcase)
- [🏛️ System Architecture](#️-system-architecture)
  - [1. End-to-End System Flow](#1-end-to-end-system-flow)
  - [2. Hybrid Retrieval & Score Fusion Pipeline](#2-hybrid-retrieval--score-fusion-pipeline)
  - [3. Language-Adaptive Prompt Architecture](#3-language-adaptive-prompt-architecture)
- [🧠 Machine Learning Models & Embedding Specifications](#-machine-learning-models--embedding-specifications)
- [🔑 Environment Variables & API Keys](#-environment-variables--api-keys)
- [📂 Project Directory Structure](#-project-directory-structure)
- [⚡ Step-by-Step Setup & Execution Guide](#-step-by-step-setup--execution-guide)
  - [Step 1: Clone Repository](#step-1-clone-repository)
  - [Step 2: Environment & Dependency Setup](#step-2-environment--dependency-setup)
  - [Step 3: Docker & Database Infrastructure](#step-3-docker--database-infrastructure)
  - [Step 4: Database Migrations (Alembic)](#step-4-database-migrations-alembic)
  - [Step 5: Dataset Ingestion (400 Verses & 9,597 Glossary Entries)](#step-5-dataset-ingestion-400-verses--9597-glossary-entries)
  - [Step 6: Batch Dense Vector Embeddings Generation](#step-6-batch-dense-vector-embeddings-generation)
  - [Step 7: Launch the Web Application & UI](#step-7-launch-the-web-application--ui)
- [🎬 Interactive Auto-Demo Tour](#-interactive-auto-demo-tour)
- [🧪 Testing & Benchmarking](#-testing--benchmarking)
- [📡 API Reference](#-api-reference)
- [🛡️ Production Fallback & Resilience Strategy](#️-production-fallback--resilience-strategy)

---

## 🖥️ Live Application Showcase

| Grounded Olai Chat & Retrieval Trace | Verse Detail Drawer (Tamil & English) |
| :---: | :---: |
| <img src="./docs/screenshots/02-multilingual-chat-rag.png" alt="Multilingual RAG Chat Response & Retrieval Trace" width="100%" /> | <img src="./docs/screenshots/03-verse-drawer-glossary.png" alt="Verse Detail Drawer with Original Stanza & Explanations" width="100%" /> |
| *Streamed citation-grounded answer on the Olai Suvadi scroll with cited verse chips and expandable per-verse hybrid/dense/lexical score trace.* | *Interactive slide-over drawer displaying poet attribution, Thinai/Thurai metadata, original Sangam poem, bilingual tabs, and word-by-word glossary.* |

| Classical Tamil Word Dictionary | Curated Literary Collections |
| :---: | :---: |
| <img src="./docs/screenshots/04-word-dictionary.png" alt="Word Dictionary Search across 9,597 Glossary Entries" width="100%" /> | <img src="./docs/screenshots/05-literary-collections.png" alt="Literary Collections by Theme, Poet & Thinai" width="100%" /> |
| *Fuzzy & cross-script lookup across 9,597 classical glossary entries (Tamil, Thanglish, or English) linking straight into the verse reader.* | *One-click exploration across historical themes (War & Valor, Generosity), poets (Avvaiyar, Kapilar), and Classical Thinais.* |

---

## 🏛️ System Architecture

### 1. End-to-End System Flow

```
                                  USER QUERY
                        (Tamil / English / Thanglish)
                                      │
                                      ▼
                        ┌───────────────────────────┐
                        │     Query Processor       │
                        │  - Unicode NFC Normalizer │
                        │  - Elongation Compressor  │
                        │  - Syllabic Transliterate │
                        │  - Ordinal Number Parser  │
                        │  - Poet/King/Thinai Parser│
                        └─────────────┬─────────────┘
                                      │
               ┌──────────────────────┼──────────────────────┐
               ▼                      ▼                      ▼
   ┌───────────────────────┐ ┌──────────────────────┐ ┌───────────────────────┐
   │     Dense Search      │ │    Lexical Search    │ │  pg_trgm Fuzzy Search │
   │ LaBSE 768-d Vector    │ │ PostgreSQL TSVECTOR  │ │ GIN Trigram Indexes   │
   │ Cosine Similarity     │ │ GIN Full-Text Index  │ │ Cross-Script Poet &   │
   │ (Top 50 Candidates)   │ │ (Top 50 Candidates)  │ │ King Matches (Top 15) │
   └───────────┬───────────┘ └──────────┬───────────┘ └───────────┬───────────┘
               │                        │                         │
               └──────────────────────┬─┴─────────────────────────┘
                                      ▼
                        ┌───────────────────────────┐
                        │ Calibrated RRF Fusion     │
                        │ - Script-aware weights    │
                        │ - Verse number boost      │
                        │ - Similarity / OOS gate   │
                        └─────────────┬─────────────┘
                                      ▼
                        ┌───────────────────────────┐
                        │   Cross-Encoder Rerank    │
                        │  bge-reranker-v2-m3       │
                        │ (Top candidate reranking) │
                        └─────────────┬─────────────┘
                                      │ Top Retrieved Verses + Poet Attribution
                                      ▼
                        ┌───────────────────────────┐
                        │ Language-Adaptive Prompt  │
                        │ - Tamil -> Pure தமிழ்     │
                        │ - English -> English      │
                        │ - Thanglish -> Thanglish  │
                        │ (Top-1 Verse Rich Context)│
                        └─────────────┬─────────────┘
                                      │
                                      ▼
                        ┌───────────────────────────┐
                        │ Streaming LLM Generation  │
                        │ - Sarvam AI (sarvam-105b) │
                        │ - Claude (Haiku 4.5)      │
                        │ - Fallback / Retry Layer  │
                        └─────────────┬─────────────┘
                                      │
                                      ▼
                        ┌───────────────────────────┐
                        │   Frontend Web UI & SSE   │
                        │ http://127.0.0.1:7861     │
                        │ Candidate Cards + Stream  │
                        └───────────────────────────┘
```

---

### 2. Tri-Stream Hybrid Retrieval & Score Fusion Pipeline

The retrieval engine bridges the gap between classical 2,000-year-old Tamil poetry, modern colloquial Tamil, and informal Romanized Thanglish through an advanced multi-stage architecture:

1. **Query Pre-Processing & Normalization**:
   - **Vowel & Consonant Normalization**: Compresses multi-character elongations (e.g., `"sooollluuu brooo"` $\rightarrow$ `"sollu bro"`) while strictly preserving genuine Tamil geminate digraphs (`tt`, `ll`, `rr`).
   - **Syllabic Thanglish Transliteration**: Deconstructs Latin representations into phonetic Tamil clusters (`adhiman` $\rightarrow$ `அதியமான்`, `kaga` $\rightarrow$ `க்காக`, `paatu` $\rightarrow$ `பாட்டு`) with robust fallback for out-of-vocabulary words.
   - **Entity & Ordinal Extraction**: Robustly detects verse numbers (both Hindu-Arabic numerals `"192"` and Tamil ordinals `"பத்தொன்பதாம்"` using Unicode word boundaries), Thinai categories, and Poet/Patron names.
2. **Tri-Stream Retrieval**:
   - **Dense Vector Search (LaBSE)**: Encodes queries using 768-dimensional LaBSE embeddings, querying PostgreSQL via `pgvector` HNSW cosine index (`ix_verse_embeddings_hnsw_cosine`, cosine distance `<=>`). Retrieves top 50 semantic candidates, plus secondary transliterated/concept-expanded passes when applicable.
   - **Lexical Full-Text Search (`tsvector`)**: Searches original classical Tamil, modern commentaries, and English translations with `websearch_to_tsquery` over PostgreSQL GIN indexes (`0.40+` coverage across curated stopword-filtered tokens). Retrieves top 50 lexical candidates.
   - **Cross-Script Fuzzy Retrieval (`pg_trgm`)**: Trigram similarity matching over `poet`, `patron`, `title`, and `verse_glossary_entries.modern_tamil`. Converts Romanized author/patron tokens into Tamil script to catch spelling mistakes and phonological variations. Retrieves top 15 fuzzy candidates.
3. **Calibrated Reciprocal Rank Fusion & Relevance Gating**:
   - **Calibrated RRF (`k = 20`) & Script-Aware Weights**: Fuses dense, lexical, and fuzzy streams using script-tailored weighting (Tamil: `0.40` dense / `0.45` lexical / `0.15` fuzzy; Thanglish: `0.25` / `0.45` / `0.30`; English: `0.65` / `0.30` / `0.05`).
   - **Exact Verse & Entity Filters**: Supports multi-verse lookups (`Verses 2 and 18`), OCR-tolerant poet/patron matching, Thinai filtering (`#thinaiFilter`), and secondary concept-expansion merging.
   - **Out-of-Scope & Low-Similarity Gate**: Rejects irrelevant out-of-domain queries (`max_raw_sim < 0.25` with zero lexical/fuzzy matches, or detected non-literary domains) so unsupported queries never hallucinate citations.
4. **Cross-Encoder Re-Ranking (Optional)**:
   - Scores candidate verse contexts (title, poet, thinai, Tamil, and full explanations) using `BAAI/bge-reranker-v2-m3` when CUDA GPU is present or `ENABLE_LOCAL_RERANKER=true` is set (disabled on CPU by default for sub-second response latency).

---

### 3. Language-Adaptive Prompt Architecture

The system dynamically adapts its response language and tone to match the user's intent:

| Input Language / Dialect | Detection Strategy | LLM System Directive | Generated Output Style |
| :--- | :--- | :--- | :--- |
| **Tamil (தமிழ்)** | Unicode Range `\u0B80-\u0BFF` | `LANGUAGE & STYLE DIRECTIVE: TAMIL` | Fluent, expressive modern Tamil with original Sangam quotes (`பாடல் <number>`). |
| **English** | Latin characters, standard vocabulary | `LANGUAGE & STYLE DIRECTIVE: ENGLISH` | Scholarly, structured English with historical grounding (`Verse <number>`). |
| **Thanglish** | Latin script + phonetic Tamil markers (`epdi`, `solranga`, `irukku`, `kadhal`) | `LANGUAGE & STYLE DIRECTIVE: THANGLISH` | Natural, bilingual conversational Thanglish blending Latin Tamil with English. |

---

## 🧠 Machine Learning Models & Embedding Specifications

| Component | Model Name | Dimensions / Context | Role | Fallback / Behavior |
| :--- | :--- | :--- | :--- | :--- |
| **Dense Vector Embeddings** | `sentence-transformers/LaBSE` | 768 dimensions (normalized) | Encodes bilingual and cross-lingual verse and query texts | Graceful degradation to lexical-only search if PyTorch/DLL is restricted |
| **Cross-Encoder Reranker** | `BAAI/bge-reranker-v2-m3` | Multilingual Cross-Encoder | Scores and reranks the top 10 hybrid retrieval candidates | Jina Reranker API or identity rank preservation |
| **Primary Indic LLM** | `sarvam-105b` (Sarvam AI) | Indic Foundational LLM | High-fidelity Tamil response generation and cultural nuances | Automatic fallback to Claude or Retrieval-only mode |
| **Alternative Global LLM** | `claude-haiku-4-5-20251001` | High-speed Anthropic LLM | Complex multilingual reasoning and structured analysis | Automatic fallback to Sarvam or Retrieval-only mode |

---

## 🔑 Environment Variables & API Keys

The application reads configuration from `backend/.env`. A template is provided in `backend/.env.example`.

### Required & Optional Variables

```ini
# ==============================================================================
# DATABASE CONFIGURATION
# ==============================================================================
# Port 5433 maps to the Docker container's 5432
DATABASE_URL=postgresql+pg8000://purananuru:purananuru_dev@localhost:5433/purananuru

# ==============================================================================
# LLM PROVIDERS & API KEYS
# ==============================================================================
# Sarvam AI (Recommended for Tamil)
# Obtain from: https://www.sarvam.ai/
SARVAM_AI_API_KEY=your_sarvam_api_key_here
SARVAM_MODEL=sarvam-105b

# Anthropic Claude (Recommended for English & Complex Reasoning)
# Obtain from: https://console.anthropic.com/
ANTHROPIC_API_KEY=your_anthropic_api_key_here
ANTHROPIC_MODEL=claude-haiku-4-5-20251001

# Preferred LLM provider ('sarvam' or 'claude')
LLM_DEFAULT_PROVIDER=sarvam

# LLM Retry & Timeout Settings
LLM_MAX_RETRIES=2
LLM_RETRY_DELAY=1.0

# Optional Reranker / Embedding API Keys
JINA_API_KEY=
Gemini_API_Key=
```

> [!NOTE]
> **No LLM API Key?** The system runs smoothly in **Retrieval-Only Mode**. It will retrieve, rerank, and display the exact matching verses with full metadata, Tamil stanzas, and English explanations even without an LLM key.

---

## 📂 Project Directory Structure

```text
purananuru-rag/
├── app.py                             # 🚀 Root Application Entry Point (FastAPI + Static UI Server)
├── README.md                          # 📖 Master Documentation
├── .gitignore                         # 🛡️ Git hygiene rules (.env, venvs, cache excluded)
│
├── backend/                           # ⚙️ Python Backend Services
│   ├── .env.example                   # Environment variable template
│   ├── alembic.ini                    # Alembic migration configuration
│   ├── requirements.txt               # Python package dependencies
│   ├── logs/                          # Runtime log outputs (app.log)
│   │
│   ├── app/                           # Core Application Package
│   │   ├── config.py                  # Pydantic Settings & environment validation
│   │   ├── database.py                # SQLAlchemy engine & session factory
│   │   ├── main.py                    # Standalone FastAPI application
│   │   ├── api/
│   │   │   └── router.py              # REST API endpoints (/api/query, /api/health)
│   │   ├── llm/
│   │   │   └── llm_service.py         # Multi-provider streaming LLM service (Sarvam/Claude)
│   │   ├── models/                    # SQLAlchemy ORM Data Models
│   │   │   ├── book.py                # Book metadata (Purananuru)
│   │   │   ├── verse.py               # 400 Verses, Tamil/English, TSVECTOR
│   │   │   ├── verse_embedding.py     # 768-d pgvector embeddings
│   │   │   └── verse_glossary_entry.py# 9,597 Word-by-word glossary definitions
│   │   ├── rag/                       # Retrieval & RAG Components
│   │   │   ├── embedding.py           # LaBSE SentenceTransformer service (cache-first loading)
│   │   │   ├── hybrid_retrieval.py    # Calibrated RRF (Dense + Lexical + Fuzzy) search & gating
│   │   │   ├── hyde.py                # Optional HyDE query expansion helper (Ollama)
│   │   │   ├── query_processing.py    # Unicode normalization, ordinals, OOS & entity detection
│   │   │   ├── reranker.py            # Cross-encoder reranker
│   │   │   └── thanglish_transliteration.py # Thanglish transliteration dictionary
│   │   ├── services/
│   │   │   └── catalog.py             # Shared dictionary, verse detail, thinai & health queries
│   │   └── utils/
│   │       ├── logger.py              # Centralized logging utility
│   │       └── text_normalizer.py     # Unicode NFC & ZWNJ cleaner
│   │
│   ├── migrations/                    # Alembic Database Migrations
│   │   └── versions/
│   │       ├── a5db1881bb0d_create_initial_literature_schema.py
│   │       ├── 0c96eb797aea_add_verse_full_text_search_vector.py
│   │       ├── b6e1a90c23f1_add_pg_trgm_fuzzy_indexes.py
│   │       └── c7f2a10b4e91_add_pgvector_hnsw_index.py
│   │
│   ├── scripts/                       # Operational & Ingestion Scripts
│   │   ├── ingest.py                  # Ingests Golden_Dataset.json into PostgreSQL
│   │   ├── generate_embeddings.py     # Generates LaBSE embeddings into pgvector
│   │   ├── run_all_tests.py           # Shim forwarding to scripts/quality/run_all_tests.py
│   │   ├── quality/run_all_tests.py   # Master unit test suite runner
│   │   ├── analyze_dataset.py         # Data validation & field coverage inspection
│   │   └── data_pipeline/             # Reorganized ingestion & embedding pipelines
│   │
│   └── tests/                         # Automated Test Suites
│       ├── unit/                      # Unit tests (models, normalizer, query processor)
│       ├── integration/               # Integration tests (hybrid search, LLM streaming)
│       └── eval/                      # Evaluation benchmark scripts
│
├── data/                              # 📚 Literature Datasets
│   ├── Golden_Dataset.json            # 400 Verses with poets, poems, explanations & glossaries
│   ├── evaluation_questions.json      # Gold evaluation test queries
│   └── evaluation_questions_200.json  # Extended 200-question evaluation benchmark
│
├── docs/                              # Technical & Project Documentation
│   ├── ARCHITECTURE.md                # Full contributor & RAG technical guide
│   └── DEVELOPMENT_STATUS.md          # Historical milestone status notes
│
├── infrastructure/docker/             # 🐳 Container Infrastructure
│   └── docker-compose.yml             # PostgreSQL 16 + pgvector container
│
└── ui/                                # 🎨 Classical Tamil Heritage Web UI
    ├── index.html                     # Responsive application single-page interface
    ├── css/
    │   └── styles.css                 # Ancient parchment styling, scrollbars, responsive design
    ├── js/
    │   ├── app.js                     # Chat interface, NDJSON stream parsing, verse cards
    │   ├── config.js                  # Frontend configuration settings
    │   └── demo_tour.js               # 🎬 Automated, synchronized narration demo tour
    └── img/                           # Assets (Olaichuvadi manuscripts, battlefields, emblems)
```

---

## ⚡ Quick Start: One-Click Setup (Recommended)

Instead of manually running 6 separate terminal commands, we provide a unified **One-Click Master Setup Script** (`setup.py`) that automates everything:

```bash
# 1. Clone repository
git clone https://github.com/Gokul-Elangovan/purananuru-rag.git
cd purananuru-rag

# 2. Setup Python environment & install dependencies
python -m venv backend/.venv
# On Windows: backend\.venv\Scripts\activate
# On Linux/macOS: source backend/.venv/bin/activate
pip install -r backend/requirements.txt

# 3. Run the One-Click Setup Script
python setup.py
```

### What `python setup.py` Does Automatically:
1. **Validates Python (3.10+)** and environment prerequisites.
2. **Generates `.env`** configuration from `.env.example` if missing.
3. **Starts PostgreSQL 16 + pgvector** container via Docker on port `5433`.
4. **Polls database connectivity** with automatic retry until healthy.
5. **Applies Alembic schema migrations** (`alembic upgrade head`).
6. **Ingests all 400 verses & 9,597 glossary entries** with Unicode NFC normalization.
7. **Loads 400 vector embeddings instantly** from pre-computed cache (`data/embeddings_cache.json`) in **under 2 seconds** (or recalculates via LaBSE with `--recompute-embeddings`).
8. **Validates active LLM providers** (Sarvam AI / Claude / Retrieval-Only).

> [!TIP]
> **Want to run the app immediately upon setup?**
> ```bash
> python setup.py --start
> ```
> This completes the setup and automatically boots the web app on `http://127.0.0.1:7861`.

---

## 🛠️ Detailed Step-by-Step Manual Setup Guide

If you prefer executing each step manually for granular control or customized environments, follow the steps below:

### Step 1: Clone Repository

```bash
git clone https://github.com/Gokul-Elangovan/purananuru-rag.git
cd purananuru-rag
```

---

### Step 2: Environment & Dependency Setup

Ensure you have **Python 3.10+** installed.

#### On Windows (PowerShell):
```powershell
# Create Python virtual environment
python -m venv backend/.venv

# Activate virtual environment
backend\.venv\Scripts\Activate.ps1

# Upgrade pip and install required packages
pip install --upgrade pip
pip install -r backend/requirements.txt
```

#### On Linux / macOS:
```bash
# Create Python virtual environment
python3 -m venv backend/.venv

# Activate virtual environment
source backend/.venv/bin/activate

# Upgrade pip and install required packages
pip install --upgrade pip
pip install -r backend/requirements.txt
```

#### Configure `.env` File:
Copy the example file and add your credentials:
```bash
cp backend/.env.example backend/.env
```
Open `backend/.env` in an editor and set your `SARVAM_AI_API_KEY` or `ANTHROPIC_API_KEY` and verify `DATABASE_URL`:
```ini
DATABASE_URL=postgresql+pg8000://purananuru:purananuru_dev@localhost:5433/purananuru
SARVAM_AI_API_KEY=your_actual_key_here
LLM_DEFAULT_PROVIDER=sarvam
```

---

### Step 3: Docker & Database Infrastructure

The database requires **PostgreSQL 16** with the **pgvector** extension. Running it locally via Docker ensures full isolation, zero port conflicts, and unconstrained vector storage.

#### A. If Docker is Not Yet Installed on Your Machine:
- **Windows**:
  1. Download [Docker Desktop for Windows](https://docs.docker.com/desktop/setup/install/windows-install/).
  2. If prompted for WSL 2, open PowerShell as Administrator and run: `wsl --install` or `wsl --update`.
  3. During Docker installation, leave **"Use WSL 2 instead of Hyper-V"** checked.
  4. Launch **Docker Desktop** from your Start menu and wait until the status in the bottom-left turns green (**"Engine running"**).
- **macOS**:
  1. Download [Docker Desktop for Mac](https://docs.docker.com/desktop/setup/install/mac-install/) (select Apple Silicon or Intel).
  2. Drag to `Applications` and launch Docker Desktop.
- **Linux**:
  ```bash
  sudo apt-get update
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
  sudo usermod -aG docker $USER
  ```

---

#### B. Start the Database Container:
The Docker Compose file is located at `infrastructure/docker/docker-compose.yml`.

> [!IMPORTANT]
> The database container is mapped to host port **5433** (container port **5432**) to avoid conflicting with any locally installed PostgreSQL instance.

```bash
docker compose -f infrastructure/docker/docker-compose.yml up -d
```
*(Or if using the legacy CLI: `docker-compose -f infrastructure/docker/docker-compose.yml up -d`)*

#### Verify Container Status:
```bash
docker ps --filter "name=purananuru-postgres"
```
You should see status `Up (healthy)`.

---

### Step 4: Database Migrations (Alembic)

Initialize the relational tables, foreign key constraints, `pgvector` vector extension, and PostgreSQL full-text search `TSVECTOR` indices.

```bash
# Navigate to backend directory
cd backend

# Apply migrations
alembic upgrade head

# Return to root directory
cd ..
```

This creates:
- `books`: Stores collection metadata.
- `verses`: Stores 400 verse records, original Tamil stanzas, English translations, poet attribution, and `search_vector`.
- `verse_embeddings`: Stores 768-dimensional vector representations with cosine distance index.
- `verse_glossary_entries`: Stores 9,597 granular word-by-word definitions.

---

### Step 5: Dataset Ingestion (400 Verses & 9,597 Glossary Entries)

Ingest and normalize the dataset from `data/Golden_Dataset.json` into PostgreSQL:

```bash
# Windows
backend\.venv\Scripts\python.exe backend/scripts/ingest.py

# Linux / macOS
python backend/scripts/ingest.py
```

**What this step does:**
1. Loads `data/Golden_Dataset.json`.
2. Validates schema completeness and required fields across all 400 verses.
3. Applies **Unicode NFC Normalization** and strips Zero-Width Non-Joiners (`U+200C`).
4. Performs atomic upserts into `books`, `verses`, and `verse_glossary_entries`.

---

### Step 6: Batch Dense Vector Embeddings Generation

Generate 768-dimensional dense vector embeddings using **LaBSE** for all 400 verses:

```bash
# Windows
backend\.venv\Scripts\python.exe backend/scripts/generate_embeddings.py

# Linux / macOS
python backend/scripts/generate_embeddings.py
```

**What this step does:**
1. Connects to PostgreSQL and identifies verses missing embeddings.
2. Constructs unified contextual strings (original Tamil text + English explanation + themes + poet).
3. Encodes vectors in batches of 32 using `sentence-transformers/LaBSE`.
4. Stores normalized vectors in the `verse_embeddings` table.

---

### Step 7: Launch the Web Application & UI

Start the full-stack server hosting both the FastAPI backend and the static UI:

```bash
# Windows
backend\.venv\Scripts\python.exe app.py

# Linux / macOS
python app.py
```

Console Output:
```text
============================================================
📜 Purananuru RAG is running!
👉 Open in your browser: http://127.0.0.1:7861
============================================================
```

Now open **http://127.0.0.1:7861** in any web browser.

---

## 🎬 Interactive Auto-Demo Tour

> 📹 **Watch the Full Demo Walkthrough on YouTube:** [Purananuru RAG — End-to-End Walkthrough](https://youtu.be/cZINcqHcPlY)

The application includes a built-in automated guided walkthrough directly in the header for live demos and portfolio presentations:

1. Click the **`🎬 Auto Demo`** button in the header.
2. The button transforms into **`[ 🔴 Stop Demo ]`** and the system will automatically:
   - Select query categories across **Tamil**, **English**, and **Thanglish**.
   - Type queries with human-like keystroke intervals.
   - Execute retrieval, display matching verse cards with poet attribution, and stream AI explanations.
   - Cycle through scenes following a pre-timed, synchronized cadence.
3. Click **`[ 🔴 Stop Demo ]`** at any point to regain manual control.

---

## 🧪 Testing & Benchmarking

### 1. Run the Entire Automated Test Suite
To run all unit and integration tests:

```bash
# Windows
backend\.venv\Scripts\python.exe backend/scripts/run_all_tests.py

# Linux / macOS
python backend/scripts/run_all_tests.py
```

### 2. Run Retrieval Evaluation Benchmarks
Benchmark retrieval accuracy against the golden evaluation dataset:

```bash
# Evaluate Hybrid Retrieval (Dense + Lexical)
python backend/tests/eval/evaluate_hybrid_retrieval.py

# Evaluate Pure Dense Baseline
python backend/tests/eval/evaluate_retrieval.py
```

Evaluation metrics computed:
- **Hit@1, Hit@3, Hit@5**
- **Mean Reciprocal Rank (MRR)**
- Output JSON reports are saved to `backend/reports/`.

---

## 📡 API Reference

### 1. `GET /api/config`
Retrieves currently loaded and available LLM providers.
```json
{
  "providers": [
    { "key": "sarvam", "label": "Sarvam AI (sarvam-105b)" },
    { "key": "claude", "label": "Claude Haiku" }
  ]
}
```

### 2. `POST /api/chat`
Streams newline-delimited JSON (`application/x-ndjson`) events.

**Request Payload:**
```json
{
  "message": "யாதும் ஊரே யாவரும் கேளிர் பற்றி விளக்குக",
  "provider": "sarvam",
  "top_k": 3,
  "thinai": null
}
```

**Streamed Event Types:**
- `meta`: Query classification details (script, detected verse numbers, thinai, out-of-scope flag, tokens).
- `results`: Array of retrieved verse cards with hybrid, dense, lexical, and fuzzy rank/score metadata.
- `token`: Chunk of streaming answer text from the LLM.
- `notice`: Informs user if running in retrieval-only mode or if no relevant verses were found.
- `done`: Signals completion of stream.

### 3. Catalog, Dictionary & Health Endpoints
- `GET /health`: Returns database readiness counts (`verses`, `embeddings`, `glossary_entries`), model status, and loaded LLM providers (`503` if PostgreSQL is unreachable).
- `GET /api/thinais`: Returns canonical Classical Tamil Thinai categories with corpus verse counts.
- `GET /api/dictionary?q=<term>&limit=20`: Searches 9,597 word-by-word glossary entries across Tamil, Thanglish, and English with `pg_trgm` fuzzy fallback.
- `GET /api/verses/{verse_number}`: Fetches complete verse metadata, bilingual explanations, and word-by-word glossary entries (`1–400`).

---

## 🛡️ Production Fallback & Resilience Strategy

- **PyTorch DLL / Constrained OS Policy Fallback**: If SentenceTransformers cannot load native libraries in a locked environment, the system automatically degrades to PostgreSQL `TSVECTOR` full-text search with zero downtime.
- **Provider Switching & Streaming Circuit Breaker**: If Sarvam AI encounters a rate limit or Anthropic returns an authentication failure, the system falls back to available secondary providers before any partial answer is emitted.
- **No-Key Operation**: If no external API keys are configured, the system operates in high-speed, local **Retrieval-Only Mode**, returning ranked verses, poet metadata, and bilingual translations.

---

## 📊 Comprehensive Retrieval Benchmarks


The hybrid retrieval engine (with `HyDE` and local cross-encoder disabled for sub-second CPU latency) was benchmarked across all evaluation suites after production optimization:

### 1. Golden Evaluation Suite (`data/evaluation_questions.json` — 80 Queries: 74 In-Scope + 6 Out-of-Scope)

| Category | Queries | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **English Conceptual** | 9 | 100.0% | **100.0%** | 100.0% | 100.0% | 1.0000 |
| **Exact/Literary Terminology** | 8 | 100.0% | **100.0%** | 100.0% | 100.0% | 1.0000 |
| **Tamil Exact** | 10 | 100.0% | **100.0%** | 100.0% | 100.0% | 1.0000 |
| **Thinai-specific** | 7 | 100.0% | **100.0%** | 100.0% | 100.0% | 1.0000 |
| **Thanglish** | 10 | 90.0% | **100.0%** | 100.0% | 100.0% | 0.9500 |
| **Tamil Casual / Colloquial** | 30 | 66.7% | **90.0%** | 100.0% | 100.0% | 0.7606 |
| **Overall (74 In-Scope)** | **74** | **85.14%** | **95.95%** | **100.00%** | **100.00%** | **0.8962** |
| **Out-of-Scope Rejection** | **6** | **6 / 6 (100.0%)** cleanly gated (`0` false citations) | — | — | — | — |

### 2. Additional Benchmark Suites (`Updated48` & `Thanglish25`)

| Dataset | Queries | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`data/updated_evaluation.json`** (48 Queries) | 48 | 85.42% | **89.58%** | 97.92% | 100.00% | 0.8809 |
| **`data/thanglish_evaluation_dataset_25.json`** (25 Thanglish Queries) | 25 | 68.00% | **76.00%** | 80.00% | 84.00% | 0.7224 |

---

## 🧠 Engineering Decisions & Trade-offs

| Decision | Choice Made | Alternative Considered | Rationale & Trade-off |
|---|---|---|---|
| **Vector + Lexical Storage** | Single **PostgreSQL 16** instance (`pgvector` HNSW + `TSVECTOR` GIN + `pg_trgm`) | Dedicated vector DB (Qdrant/Pinecone) + separate Postgres | Eliminates cross-database sync complexity and keeps relational verse/glossary joins transactional; trades off horizontal sharding at multi-million-vector scale. |
| **Score Fusion** | **Reciprocal Rank Fusion (RRF)** (`0.65` dense, `0.30` keyword, `0.05` fuzzy, `k=20`) | Raw cosine + BM25 linear combination | Rank-based fusion avoids score-scale mismatch between cosine similarity and Postgres `ts_rank` across Tamil, English, and Thanglish queries. |
| **Cross-Encoder Reranking** | Rerank only `RERANK_TOP_N = 10` candidates (`BAAI/bge-reranker-v2-m3`) | Rerank all 50 fused candidates | Bounds cross-encoder CPU/GPU latency per request while preserving precision on the top-10 results. |
| **LLM Resilience** | Multi-provider streaming (**Sarvam AI** / **Claude Haiku**) with retryable error classification & exponential backoff | Single-provider synchronous completion | Prevents single-vendor outages from breaking chat UX; adds provider-normalization complexity. |

---

## ⚠️ Known Limitations & Future Improvements

- **Synchronous Request Path:** Database queries (`pg8000` + SQLAlchemy `Session`) and LLM HTTP calls currently run synchronously; migrating to `asyncpg` + `httpx.AsyncClient` will improve concurrency under load.
- **Query & Embedding Caching:** Repeated queries recompute embeddings and retrieval; adding a Redis cache layer will reduce p95 latency and embedding overhead.
- **Containerized API Service:** `docker-compose.yml` currently provisions PostgreSQL (`pgvector:pg16`); adding a backend `Dockerfile` and pinned dependencies will enable one-command full-stack deployment.
- **Rate Limiting & Request Tracing:** Adding per-IP rate limiting on `/api/query` and `X-Request-ID` correlation headers for end-to-end latency observability.

---

## 📜 License, Security & Attribution

- **License**: Released under the [MIT License](./LICENSE).
- **Security**: Please review [SECURITY.md](./SECURITY.md) before reporting vulnerabilities or deploying publicly.
- **Contributing**: See [CONTRIBUTING.md](./CONTRIBUTING.md) and [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md).

If you use this repository or dataset in your research or project:

```bibtex
@software{purananuru_rag_2026,
  author = {Gokul Elangovan},
  title = {Purananuru RAG: Classical Sangam Tamil Literature Search and Generation System},
  year = {2026},
  url = {https://github.com/Gokul-Elangovan/purananuru-rag}
}
```

---

<div align="center">
  <sub>Built with ❤️ for Classical Tamil Sangam Literature</sub>
</div>