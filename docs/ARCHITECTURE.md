# Purananuru RAG — Technical Architecture & Developer Guide

Complete technical documentation covering datasets, database schema, indexing, query processing, tri-stream hybrid retrieval, Reciprocal Rank Fusion (RRF), cross-encoder reranking, LLM streaming, API contracts, frontend design, evaluation methodology, and extension points for open-source contributors.

---

## 1. System Overview & End-to-End Request Flow

Purananuru RAG is a bilingual/cross-lingual Retrieval-Augmented Generation system over the classical Sangam Tamil anthology *Purananuru* (400 poems), supporting queries in **Tamil (`தமிழ்`)**, **English**, and **Romanized Thanglish**.

```mermaid
flowchart TD
    Q["User Query (Tamil / English / Thanglish)"] --> QP["QueryProcessor (query_processing.py)"]
    QP -->|"OOS domain detected"| OOS["Reject early -> []"]
    QP -->|"Normalized + Transliterated + Entities + Verse #s"| HYDE{"ENABLE_HYDE?"}
    HYDE -->|"true (Ollama)"| HY["HyDEService (qwen2.5:3b)"]
    HYDE -->|"false (default CPU)"| RET["HybridRetrievalService (hybrid_retrieval.py)"]
    HY --> RET

    subgraph PG ["PostgreSQL 16 + pgvector + pg_trgm"]
        S1["Stream 1: Dense Vector (LaBSE 768-d, HNSW cosine)"]
        S2["Stream 2: Lexical FTS (TSVECTOR websearch -> OR fallback)"]
        S3["Stream 3: Fuzzy Cross-Script (pg_trgm poet/patron/title/glossary)"]
    end

    RET --> S1
    RET --> S2
    RET --> S3

    S1 --> GATE{"Relevance & Similarity Gate"}
    S2 --> GATE
    S3 --> GATE

    GATE -->|"No lex/fuzzy & sim < threshold"| EMPTY["Return [] -> UI no_results"]
    GATE -->|"Pass"| RRF["Calibrated RRF (k=20) + Script Weights + Metadata & Verse Boosts"]
    RRF -->|"Merge secondary lexical_expansion (if present)"| RERANK{"ENABLE_LOCAL_RERANKER / CUDA?"}
    RERANK -->|"true"| CE["RerankerService (BAAI/bge-reranker-v2-m3, Top 10)"]
    RERANK -->|"false (default CPU)"| LLM["LLMService Streaming (Claude Haiku / Sarvam AI)"]
    CE --> LLM

    LLM -->|"NDJSON Stream (meta, results, token, notice, done)"| UI["Vanilla ES Module Web UI (ui/)"]
```

---

## 2. Technology Stack & Environment Configuration

### Core Stack

| Layer | Technology | Role | Source |
|---|---|---|---|
| **Web Server & API** | FastAPI + Uvicorn | Serves static UI (`/`) + NDJSON chat & REST endpoints | `app.py`, `backend/app/main.py`, `backend/app/api/router.py` |
| **Database & Vector Store** | PostgreSQL 16 (`pgvector:pg16`) | Relational store + 768-d HNSW vector + `TSVECTOR` + `pg_trgm` | `infrastructure/docker/docker-compose.yml`, `backend/app/database.py` |
| **ORM & Migrations** | SQLAlchemy 2.0 + Alembic (`pg8000`) | Declarative models, pooled sessions, schema migrations | `backend/app/models/`, `backend/migrations/` |
| **Config & Validation** | Pydantic Settings V2 + Pydantic V2 | Typed env loading + API input validation | `backend/app/config.py`, `backend/app/schemas/query.py` |
| **Dense Embeddings** | `sentence-transformers/LaBSE` (768-d) | Multilingual Tamil–English–mixed embedding encoder | `backend/app/rag/embedding.py` |
| **Cross-Encoder Reranker** | `BAAI/bge-reranker-v2-m3` | Optional Top-10 pairwise semantic cross-attention reranker | `backend/app/rag/reranker.py` |
| **Optional HyDE** | Ollama REST API (`qwen2.5:3b` default) | Optional hypothetical Sangam expansion for ambiguous queries | `backend/app/rag/hyde.py` |
| **LLM Generation** | Anthropic (`claude-haiku-4-5-20251001`) / Sarvam AI (`sarvam-105b`) | Language-adaptive grounded streaming synthesis | `backend/app/llm/llm_service.py` |
| **Frontend** | Vanilla HTML / CSS / ES Modules | Zero-build browser UI preserving classical *Olai Suvadi* styling | `ui/index.html`, `ui/css/styles.css`, `ui/js/` |

### Environment Variables (`backend/.env` & Process Environment)

Configuration is loaded by `Settings` in [backend/app/config.py](file:///d:/Agentic%20AI%20Dev/Vibe%20Coding/purananuru-rag/backend/app/config.py) from `backend/.env` (template at `backend/.env.example`):

- **Database**: `DATABASE_URL` (e.g., `postgresql+pg8000://purananuru:purananuru_dev@localhost:5433/purananuru`)
- **LLM Providers**: `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` (default `claude-haiku-4-5-20251001`), `SARVAM_AI_API_KEY`, `SARVAM_MODEL` (default `sarvam-105b`), `LLM_DEFAULT_PROVIDER` (`claude` or `sarvam`), `LLM_MAX_RETRIES` (default `2`), `LLM_RETRY_DELAY` (default `1.0`)
- **Server & CORS** (`app.py`): `HOST` (default `127.0.0.1`), `PORT` (default `7861`), `ALLOWED_ORIGINS` (default `http://127.0.0.1:7861,http://localhost:7861`)
- **Optional Retrieval Modules**:
  - `ENABLE_LOCAL_RERANKER` (`false` by default; auto-enabled on CUDA or set `true` for CPU)
  - `ENABLE_HYDE` (`false` by default), `OLLAMA_HOST` (`http://127.0.0.1:11434`), `OLLAMA_MODEL` (`qwen2.5:3b`), `HYDE_TIMEOUT` (`4.0`)

SQLAlchemy connection pooling in `backend/app/database.py` is configured with `pool_pre_ping=True`, `pool_size=10`, `max_overflow=20`, `pool_recycle=1800`, and `pool_timeout=15`.

---

## 3. Dataset, Representation & Database Schema

### Source Corpus (`data/Golden_Dataset.json`)

- **Size**: `400` verses (`verse_number` `1..400`), `211` unique poet strings, `76` distinct compound `thinai` strings (including compound `thinai + thurai` metadata strings and historical spelling/OCR variants), and `9,597` word-by-word glossary entries (`word_by_word`).
- **Verse JSON Keys**:
  `verse_number`, `title`, `poet`, `patron`, `thinai`, `thurai`, `notes`, `text_original`, `word_by_word`, `explanation_tamil`, `explanation_english`, `themes`, `key_phrases`.
- **Precomputed Vector Cache**: `data/embeddings_cache.json` stores `768`-dim normalized LaBSE vectors generated from `build_verse_embedding_text(verse)` in [backend/app/rag/text_builder.py](file:///d:/Agentic%20AI%20Dev/Vibe%20Coding/purananuru-rag/backend/app/rag/text_builder.py), allowing `setup.py` to seed vectors in seconds without recomputing from scratch (`--recompute-embeddings` recalculates via `generate_embeddings.py`).

Unified dense embedding text format (`build_verse_embedding_text`):
```text
Title: <title>
Poet: <poet>
Patron: <patron>
Thinai: <thinai>
Thurai: <thurai>
Original Tamil: <text_original>
Tamil Explanation: <explanation_tamil>
English Explanation: <explanation_english>
Themes: <comma-joined themes>
Key Phrases: <comma-joined key_phrases>
```

### PostgreSQL Relational + Vector Schema

Defined via SQLAlchemy ORM in [backend/app/models/](file:///d:/Agentic%20AI%20Dev/Vibe%20Coding/purananuru-rag/backend/app/models/) and versioned via 4 Alembic migrations:

1. `a5db1881bb0d_create_initial_literature_schema.py` — creates:
   - `books` (`id`, unique `name`, `language`, `description`, timestamps)
   - `verses` (`id`, `book_id` FK, `verse_number`, unique `(book_id, verse_number)`, `title`, `poet`, `patron`, `thinai`, `thurai`, `notes`, `text_original`, `explanation_tamil`, `explanation_english`, `themes` JSONB, `key_phrases` JSONB, timestamps)
   - `verse_embeddings` (`id`, `verse_id` FK cascade, `embedding_type`, `embedding Vector(768)`, `model_name`, unique `(verse_id, embedding_type, model_name)`)
   - `verse_glossary_entries` (`id`, `verse_id` FK cascade, `phrase`, `english`, `modern_tamil`, `grammar`, index `ix_verse_glossary_entries_phrase`)
2. `0c96eb797aea_add_verse_full_text_search_vector.py` — adds persisted generated column `verses.search_vector` (`TSVECTOR`, weighted using `'simple'` config so classical Tamil tokens are never mangled by an English stemmer) + GIN index `ix_verses_search_vector`:
   - **Weight `'A'`**: `title`, `text_original`, `poet`, `patron`, `thinai`, `thurai`
   - **Weight `'B'`**: `explanation_tamil`, `explanation_english`
   - **Weight `'C'`**: `notes`, `themes::text`, `key_phrases::text`
3. `b6e1a90c23f1_add_pg_trgm_fuzzy_indexes.py` — enables `pg_trgm` and adds GIN trigram indexes (`gin_trgm_ops`): `ix_verses_poet_trgm`, `ix_verses_patron_trgm`, `ix_verses_title_trgm`, `ix_verse_glossary_phrase_trgm`, `ix_verse_glossary_modern_tamil_trgm`.
4. `c7f2a10b4e91_add_pgvector_hnsw_index.py` — adds pgvector HNSW cosine index `ix_verse_embeddings_hnsw_cosine` on `verse_embeddings (embedding vector_cosine_ops)` with `m = 16, ef_construction = 64`.

---

## 4. Query Processing & Cross-Script Normalization

Implemented in [backend/app/rag/query_processing.py](file:///d:/Agentic%20AI%20Dev/Vibe%20Coding/purananuru-rag/backend/app/rag/query_processing.py), [backend/app/rag/thanglish_transliteration.py](file:///d:/Agentic%20AI%20Dev/Vibe%20Coding/purananuru-rag/backend/app/rag/thanglish_transliteration.py), and [backend/app/utils/text_normalizer.py](file:///d:/Agentic%20AI%20Dev/Vibe%20Coding/purananuru-rag/backend/app/utils/text_normalizer.py).

`QueryProcessor.process(query)` outputs a `ProcessedQuery` dataclass with:
`original_query`, `normalized_query`, `script`, `is_thanglish`, `transliterated_query`, `extracted_author`, `extracted_thinai`, `extracted_verse_number`, `lexical_expansion`, `extracted_verse_numbers`, `is_out_of_scope_domain`.

### Processing Steps

1. **Text Normalization (`normalize_text`)**:
   - Applies Unicode `NFC` normalization and strips Zero-Width Non-Joiners (`U+200C`) / zero-width characters (`U+200B`, `U+FEFF`).
   - Collapses stretched colloquial letters (`3+` identical consecutive characters → 1 or 2, preserving valid Tamil geminates like `tt`, `ll`, `rr`).
2. **Script & Thanglish Classification (`_detect_script`, `_detect_thanglish`)**:
   - Counts Tamil (`U+0B80..U+0BFF`) vs Latin characters to assign `script` in `{"tamil", "latin", "mixed", "unknown"}`.
   - Avoids false-positive Thanglish classification on plain English queries (including single English theme words via `ENGLISH_INDICATORS`) while catching Romanized vocabulary (`SANAGAM_DICTIONARY` lookup keys `_DICT_LOOKUP`, `THANGLISH_KEYWORDS`, `CONVERSATIONAL_THANGLISH`, `THANGLISH_PATTERNS`).
3. **Thanglish Transliteration (`ThanglishTransliterationService`)**:
   - Uses longest-prefix/exact lookup against `SANAGAM_DICTIONARY` (`+195` added Sangam & modern Thanglish inflection entries), passes through standard English tokens in `ENGLISH_PASSTHROUGH_WORDS` cleanly, and falls back to syllabic Tamil vowel/consonant reconstruction (`'f' -> 'ப்'`, word-final `'n' -> 'ன்'`).
4. **Entity, Verse Number & Theme Extraction**:
   - **Verse Numbers**: Detects digits (`Verse 18`, `புறநானூறு 192`), English/Tamil/Thanglish ordinals (`Ezhaam paadal`, `இருபதாம் பாடலில்`), and plural references (`Verses 2 and 18` via `_extract_verse_numbers`).
   - **Poets & Patrons (`known_authors`)**: Maps transliterated and Tamil spellings to DB stems tolerant of historical dataset spellings/OCR variants (e.g., `ஔவை`/`ஒளவை`, `காரிக்கண்ண`/`காரிகழோர்`, `கோவூர்`, `கபிலர்`, `அதியமான்`, `நரிவெரூஉ`, `காவற்`).
   - **Thinais (`known_thinais`)**: Maps transliterated/Tamil thinai names (`Paadaan`, `Vagai`, `Tumbai`, `Pothuviyal`, `Kanchi`, etc.).
   - **Conceptual & Colloquial Expansion**: Maps modern Tamil/Thanglish phrasing via `COLLOQUIAL_SANGAM_MAP` (`lexical_expansion`) and resolves iconic quotations via `CANONICAL_THEME_VERSE_MAP` (e.g., `"universal brotherhood"` → `192`, `"nellikkani"` → `91`, `"undi koduthor"` → `18`).
5. **Out-of-Scope Domain Detection (`_is_out_of_scope_domain`)**:
   - Flags queries explicitly asking about non-Purananuru works or unrelated technical domains (e.g., *Tolkappiyam*, *Tirukkural*, *Silappathikaram*, *Manimekalai*, Docker/Kubernetes) when Purananuru itself is not referenced.

---

## 5. Tri-Stream Hybrid Retrieval, Fusion & Reranking

Implemented in [backend/app/rag/hybrid_retrieval.py](file:///d:/Agentic%20AI%20Dev/Vibe%20Coding/purananuru-rag/backend/app/rag/hybrid_retrieval.py). Always pass the raw `normalized_query` as `query` alongside `transliterated_query`, `lexical_expansion`, `is_thanglish`, `verse_numbers`, and `is_out_of_scope` (consistent across both `app.py` and `backend/app/api/router.py`).

### Retrieval Streams

1. **Stream 1 — Dense Vector Search (`dense_search`)**:
   - Encodes queries with `sentence-transformers/LaBSE` (cache-first loading `local_files_only=True` before network fallback, normalized 768-d embeddings).
   - Queries `VerseEmbedding.embedding.cosine_distance(query_embedding)` (`<=>` via HNSW index), converting pgvector cosine distance cleanly into similarity `1.0 - distance`.
   - Executes **Pass 1** on `normalized_query` (plus `hyde_text` if HyDE is enabled) and **Pass 2** on `transliterated_query` when distinct and containing Tamil script, merging candidates by maximum cosine similarity. Falls back to unfiltered search if `poet`/`thinai` metadata filters yield 0 rows.
2. **Stream 2 — Lexical Full-Text Search (`lexical_search`)**:
   - Strips punctuation and drops question framing via `LEXICAL_STOPWORDS` (`_filter_content_tokens`).
   - Runs `websearch_to_tsquery('simple', ...)` against `Verse.search_vector` ordered by `ts_rank_cd`; falls back cleanly to `plainto_tsquery` on syntax edge cases, then stopword-filtered OR (`" | "`) on tokens with `len >= 3` if exact AND matching finds no rows.
3. **Stream 3 — Cross-Script Fuzzy Search (`fuzzy_search`)**:
   - Extracts Tamil tokens (`len >= 3`, excluding stopwords) plus Latin words transliterated to Tamil script (on plain `latin` English queries, only capitalized proper nouns like poets/patrons/places are transliterated so English grammar doesn't inject pseudo-Tamil noise).
   - Evaluates PostgreSQL `pg_trgm` `word_similarity` against `Verse.poet`, `Verse.patron`, `Verse.title` (`min_similarity > 0.35`), and against `VerseGlossaryEntry.phrase` and `VerseGlossaryEntry.modern_tamil` (`> 0.45`).

### Relevance Gate, Calibrated RRF Fusion & Ranking

1. **Relevance Gate**:
   - Rejects immediately (`return []`) if `is_out_of_scope=True`.
   - Computes `max_raw_sim` from dense results; if there are no `target_verses`, zero lexical hits, zero fuzzy hits, and `max_raw_sim < min_gate_sim` (`0.25` by default; `0.12` when an explicit `thinai` or `poet` UI filter constrains the search space), rejects the query so out-of-scope prompts never return hallucinated citations.
2. **Calibrated Reciprocal Rank Fusion (`RRF_K = 20`)**:
   Each candidate's stream rank `r` is converted via `rrf_norm(r) = (RRF_K + 1) / (RRF_K + r)`, then weighted by query script/intent:
   - **Tamil queries**: `0.40 * Dense + 0.45 * Lexical + 0.15 * Fuzzy`
   - **Thanglish / Transliterated queries**: `0.25 * Dense + 0.45 * Lexical + 0.30 * Fuzzy`
   - **English queries**: `0.65 * Dense + 0.30 * Lexical + 0.05 * Fuzzy`
3. **Agreement, Entity & Verse Number Boosts**:
   - **Cross-stream agreement**: `+0.20` if ranked `<= 10` in `>= 2` streams, else `+0.10` if ranked `<= 25` in `>= 2` streams.
   - **Metadata boost**: `+0.25` if matched `poet` appears across `{poet, patron, title, explanation_tamil}` (space/OCR-normalized); `+0.15` if `thinai` matches.
   - **Explicit verse guarantee**: Each `vn` in `target_verses` is guaranteed inclusion with score `2.0 - 0.01 * idx` so single and multi-verse queries place requested verses first.
   - **Lexical expansion merge (`search()`)**: If `lexical_expansion` was present and no `target_verses` matched, runs an auxiliary search on `lexical_expansion` with `0.85x` weight calibration and merges missing/higher-scoring verses into the pool.
4. **Minimum Score Filter**: Drops candidates if top `hybrid_score < MIN_SCORE_THRESHOLD` (`0.05`).
5. **Cross-Encoder Reranking (`RerankerService`)**:
   - When CUDA is available or `ENABLE_LOCAL_RERANKER=true`, takes `final_results[:RERANK_TOP_N]` (`RERANK_TOP_N = 10`) and formats each verse with `_build_rerank_document`:
     `Title`, `Poet`, `Thinai`, `Tamil[:260]`, `English Meaning[:450]`, `Tamil Meaning[:450]`.
   - Scores pairs with `BAAI/bge-reranker-v2-m3` (`local_files_only=True` cache-first), attaches `rerank_score` to candidate dicts, and re-sorts the top 10 before truncating to `top_k`.
   - *Operational note*: Loading both `LaBSE` (470M params) and `bge-reranker-v2-m3` (560M params) simultaneously on low-RAM CPU machines can exceed Windows virtual memory limits, so `ENABLE_LOCAL_RERANKER` defaults to `false` on CPU for sub-second response times and memory stability.

---

## 6. Grounded LLM Streaming Layer

Implemented in [backend/app/llm/llm_service.py](file:///d:/Agentic%20AI%20Dev/Vibe%20Coding/purananuru-rag/backend/app/llm/llm_service.py):

- **Providers & Failover**: Supports `claude` (Anthropic Messages API, default `claude-haiku-4-5-20251001`) and `sarvam` (Sarvam Chat Completions API, default `sarvam-105b`). Orders providers according to `LLM_DEFAULT_PROVIDER` and retries transient errors with exponential backoff (`LLM_MAX_RETRIES`, `LLM_RETRY_DELAY`). If a primary provider fails *before* emitting any token, seamlessly fails over to the secondary provider (`provider == "auto"`).
- **Language-Adaptive Directives**: `_detect_language_mode(query, query_meta)` classifies requests into `TAMIL`, `ENGLISH`, or `THANGLISH` (`_get_language_directive`) so answers mirror the user's language and cite exact verses (`Verse <n>` / `பாடல் <n>`).
- **Multi-Verse Grounding & Safety**: `_build_user_prompt(query, results, query_meta)` formats all retrieved `top_k` verses (instead of only `results[0]`) alongside strict grounding instructions treating verse content strictly as reference data (`SYSTEM_PROMPT`). When no API keys are configured, `app.py` emits a `notice` (`kind="retrieval_only"`) and serves full verse cards cleanly.

---

## 7. API Endpoints Reference

Served by root `app.py` (Web UI + `/api/*` + `/health`) and modular FastAPI router `backend/app/main.py` (`api_router` at `/api`).

| Method & Path | Query / Body Parameters | Status Codes | Behavior & Output |
|---|---|---|---|
| `GET /health` | — | `200`, `503` | Verifies PostgreSQL connectivity via `get_database_health` returning `verses`, `embeddings`, `glossary_entries`; `app.py` also returns `embedding_model_loaded`, `reranker_loaded`, `llm_providers`. Returns `503` if DB is unreachable. |
| `GET /api/config` (`app.py`) | — | `200` | Returns active LLM providers (`providers: [{key, label}]`). |
| `GET /api/thinais` | — | `200` | Calls `list_thinais(db)` returning canonical Classical Tamil thinais with live corpus counts (`thinais: [{key, label, count}]`). |
| `GET /api/dictionary` | `q` (`1..200` chars), `limit` (`1..50`, default `20`) | `200`, `422` | Searches `verse_glossary_entries` across Tamil `phrase`, `modern_tamil`, and `english` (transliterating Romanized queries via `ThanglishTransliterationService` with `pg_trgm` fallback `> 0.35`). |
| `GET /api/verses/{verse_number}` | Path `verse_number` (`1..400`) | `200`, `404`, `422` | Returns full verse fields + ordered `glossary` list (`phrase`, `english`, `modern_tamil`, `grammar`). |
| `POST /api/query` (`router.py`) | `QueryRequest`: `{query (1..1000), thinai?, top_k (1..50)}` | `200`, `422`, `500` | Executes retrieval pipeline and returns `QueryResponse` (`query: QueryProcessedInfo`, `retrieval: RetrievalInfo`, `results: list[VerseResultItem]`). |
| `POST /api/chat` (`app.py`) | `ChatRequest`: `{message (<=1000), provider ("auto"), top_k (1..5), thinai?}` | `200` (`x-ndjson`), `422` | Streams newline-delimited JSON events: `meta` → (`notice: no_results` \| `results` → `token`\* / `notice: retrieval_only` / `error`) → `done`. `_public()` strips embedding vectors before serialization. |

---

## 8. Frontend Architecture (`ui/`)

Zero-build vanilla ES modules served directly by FastAPI `StaticFiles`:

- [ui/index.html](file:///d:/Agentic%20AI%20Dev/Vibe%20Coding/purananuru-rag/ui/index.html) & [ui/css/styles.css](file:///d:/Agentic%20AI%20Dev/Vibe%20Coding/purananuru-rag/ui/css/styles.css): Preserves the charcoal (`#100F0E`), walnut (`#352216`), gold (`#C99A52`), leaf (`#D6BD8C`), and ivory (`#F2EBDD`) *Olai Suvadi* manuscript aesthetic alongside styles for `.rtrace`, `.scores-list`, `.dict-box`, `.dict-entry`, `.gloss`, and `.menu select`.
- [ui/js/config.js](file:///d:/Agentic%20AI%20Dev/Vibe%20Coding/purananuru-rag/ui/js/config.js): Defines `API` paths (`config`, `chat`, `dictionary`, `verses`, `thinais`), `SCORE_DEFS` (including `rerank_score`, `hybrid_score`, `norm_dense_score`, `norm_lexical_score`, `fuzzy_score`, `similarity`), `CARDS`, `COLLECTIONS`, `BOOKMARK_KEY`, and `HISTORY_KEY`.
- [ui/js/app.js](file:///d:/Agentic%20AI%20Dev/Vibe%20Coding/purananuru-rag/ui/js/app.js):
  - Streams `/api/chat` NDJSON events incrementally, converts inline `Verse N` / `பாடல் N` mentions to clickable citations (`mdFinal`), and lazily fetches `/api/verses/{n}` in `citeClick`/`openDrawer` if a cited verse wasn't in `turn.results` or lacks preloaded `glossary`.
  - Renders collapsible `<details class="rtrace">` using `renderMeta()` and `scoresBlock()`.
  - Populates `#thinaiFilter` from `/api/thinais`, forwards `thinai` in chat requests, implements `Word Dictionary` view (`/api/dictionary`), persists bookmarks/chat history in `localStorage`, and exposes quick `EXAMPLES` recovery chips on `no_results`.

---

## 9. Testing & Evaluation Benchmarks

### Automated Test Suite

Run all deterministic unit & API contract tests (`56` tests across `backend/tests/unit/`):

```powershell
backend\.venv\Scripts\python.exe backend\scripts\run_all_tests.py
```

- [backend/scripts/quality/run_all_tests.py](file:///d:/Agentic%20AI%20Dev/Vibe%20Coding/purananuru-rag/backend/scripts/quality/run_all_tests.py) discovers `backend/tests/unit` (excluding interactive/external CLI scripts in `integration/` and archived `legacy/`).
- Latest post-edit verification: **56 / 56 passed** in `46.361s` (`test_api_query.py`, `test_app_production.py`, `test_query_processing.py`, `test_thanglish_transliteration.py`, `test_thanglish_robustness.py`, `test_language_adaptive_prompt.py`, `test_models.py`, `test_normalizer.py`).

### Evaluation Suites & Verified Metrics

All benchmarks run under `HyDE = OFF`, `ENABLE_LOCAL_RERANKER = false` (CPU):

| Benchmark File | Queries (In-Scope / OOS) | Recall@1 | Recall@5 | Recall@10 | Recall@20 | Precision@5 | MRR | nDCG@5 | OOS Rejection |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `data/evaluation_questions.json` (`80Q`, post-final-edit) | 74 in-scope / 6 OOS | 85.14% | 95.95% | 100.00% | 100.00% | 19.73% | 0.8962 | 0.9020 | 6 / 6 (100.0%) |
| `data/updated_evaluation.json` (`48Q`, post-final-edit) | 48 in-scope / 0 OOS | 85.42% | 89.58% | 97.92% | 100.00% | 17.92% | 0.8809 | 0.8736 | — |
| `data/thanglish_evaluation_dataset_25.json` (`25Q`, post-final-edit) | 25 in-scope / 0 OOS | 68.00% | 76.00% | 80.00% | 84.00% | 20.80% | 0.7224 | 0.7116 | — |
| `data/evaluation_questions_200.json` (`200Q`, pre-final-edit baseline check) | 190 in-scope / 10 OOS | 14.21% | 26.84% | 33.68% | 44.74% | 5.37% | 0.2072 | 0.2095 | 4 / 10 (40.0%) |

---

## 10. Open-Source Contributor Extension Recipes

1. **Add Thanglish Vocabulary or Spellings**: Edit `SANAGAM_DICTIONARY` in `backend/app/rag/thanglish_transliteration.py` (no re-ingestion needed). If a word is pure English and triggers false-positive Thanglish routing, add it to `ENGLISH_INDICATORS` in `backend/app/rag/query_processing.py` or `ENGLISH_PASSTHROUGH_WORDS`.
2. **Add Poet / Patron OCR Aliases or Theme Mappings**: Update `known_authors`, `COLLOQUIAL_SANGAM_MAP`, or `CANONICAL_THEME_VERSE_MAP` in `backend/app/rag/query_processing.py` and verify entity extraction in `backend/tests/unit/test_thanglish_robustness.py`.
3. **Modify RRF Weights or Candidate Limits**: Tune `RRF_K`, `DENSE_CANDIDATES`, `KEYWORD_CANDIDATES`, `MIN_SCORE_THRESHOLD`, and script weights inside `HybridRetrievalService.search()` (`backend/app/rag/hybrid_retrieval.py`), then validate against `data/evaluation_questions.json` and `data/thanglish_evaluation_dataset_25.json` to ensure zero regressions.
4. **Add a New LLM Provider (e.g., Ollama / OpenAI / Gemini)**: Implement a new `_stream_<provider>()` generator method and register its env vars + priority key inside `LLMService.__init__()` and `_provider_stream()` (`backend/app/llm/llm_service.py`), plus `PROVIDER_LABELS` in `app.py`.
5. **Modify PostgreSQL Schema or Add Indexes**: Update ORM models in `backend/app/models/`, create a reversible revision (`alembic -c backend/alembic.ini revision -m "..."`), and apply with `alembic -c backend/alembic.ini upgrade head`.
6. **Add Frontend Panels or Endpoints**: Expose shared DB logic in `backend/app/services/catalog.py`, wire endpoints into both `app.py` and `backend/app/api/router.py`, register URLs in `ui/js/config.js`, and render UI components in `ui/js/app.js` using existing CSS variables in `ui/css/styles.css`.
