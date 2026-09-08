# Purananuru RAG — Database Schema Specification v1

**Status:** Frozen for Version 1  
**Database:** PostgreSQL 16  
**Extension:** pgvector  
**Source dataset:** `data/Golden_Dataset.json`

## 1. Purpose

Version 1 stores the canonical Purananuru literary data, verse-level glossary data, and generated semantic embeddings required by the RAG system.

## 2. Entity Relationships

```text
books
  |
  | 1:N
  v
verses
  |\
  | \ 1:N
  |  +----------------------> verse_glossary_entries
  |
  +---- 1:N ---------------> verse_embeddings
```

## 3. Table: books

| Column | PostgreSQL Type | Nullable | Constraint |
|---|---|---:|---|
| `id` | `BIGINT` | NO | Primary key |
| `name` | `VARCHAR(200)` | NO | UNIQUE |
| `language` | `VARCHAR(50)` | NO | |
| `description` | `TEXT` | YES | |
| `created_at` | `TIMESTAMPTZ` | NO | |
| `updated_at` | `TIMESTAMPTZ` | NO | |

Initial record: `Purananuru`, language `Tamil`.

## 4. Table: verses

Core literary record. Values are ingested faithfully from the Golden Dataset.

| Column | PostgreSQL Type | Nullable | Constraint |
|---|---|---:|---|
| `id` | `BIGINT` | NO | Primary key |
| `book_id` | `BIGINT` | NO | FK → `books.id` |
| `verse_number` | `INTEGER` | NO | |
| `title` | `TEXT` | NO | |
| `poet` | `TEXT` | YES | |
| `patron` | `TEXT` | YES | |
| `thinai` | `TEXT` | YES | Preserve source value |
| `thurai` | `TEXT` | YES | Preserve source value |
| `notes` | `TEXT` | YES | |
| `text_original` | `TEXT` | NO | |
| `explanation_tamil` | `TEXT` | NO | |
| `explanation_english` | `TEXT` | NO | |
| `themes` | `JSONB` | NO | |
| `key_phrases` | `JSONB` | NO | |
| `created_at` | `TIMESTAMPTZ` | NO | |
| `updated_at` | `TIMESTAMPTZ` | NO | |

Constraints:

```sql
FOREIGN KEY (book_id) REFERENCES books(id)
UNIQUE (book_id, verse_number)
```

The dataset contains 400 records with verse numbers 1–400, with no duplicates or missing numbers.

## 5. Table: verse_glossary_entries

Normalized representation of each verse's `word_by_word` object.

| Column | PostgreSQL Type | Nullable | Constraint |
|---|---|---:|---|
| `id` | `BIGINT` | NO | Primary key |
| `verse_id` | `BIGINT` | NO | FK → `verses.id` |
| `phrase` | `TEXT` | NO | |
| `english` | `TEXT` | NO | |
| `modern_tamil` | `TEXT` | YES | |
| `grammar` | `TEXT` | YES | |
| `created_at` | `TIMESTAMPTZ` | NO | |

Constraint:

```sql
FOREIGN KEY (verse_id) REFERENCES verses(id) ON DELETE CASCADE
```

Create an index on `phrase` for direct lookup.

The current dataset contains 9,597 glossary entries. English is populated for all 9,597; Modern Tamil and Grammar are currently empty.

## 6. Table: verse_embeddings

Stores generated semantic vectors separately from literary source data.

| Column | PostgreSQL Type | Nullable | Constraint |
|---|---|---:|---|
| `id` | `BIGINT` | NO | Primary key |
| `verse_id` | `BIGINT` | NO | FK → `verses.id` |
| `embedding_type` | `VARCHAR(50)` | NO | |
| `embedding` | `VECTOR(768)` | NO | |
| `model_name` | `VARCHAR(200)` | NO | |
| `created_at` | `TIMESTAMPTZ` | NO | |

Constraints:

```sql
FOREIGN KEY (verse_id) REFERENCES verses(id) ON DELETE CASCADE
UNIQUE (verse_id, embedding_type, model_name)
```

A pgvector similarity index will be added after embeddings are loaded and retrieval behavior is verified. HNSW is the initial candidate.

## 7. Data Type Decisions

- Long literary text → `TEXT`
- Small metadata values → `VARCHAR`
- Flexible source arrays (`themes`, `key_phrases`) → `JSONB`
- Word-by-word glossary → normalized child table
- Embeddings → `VECTOR(768)`
- Primary/foreign keys → `BIGINT`
- Timestamps → `TIMESTAMPTZ`

## 8. Source-of-Truth Rule

`data/Golden_Dataset.json` remains the canonical source dataset. Version 1 ingestion must preserve source values rather than silently correcting spelling, terminology, Thinai/Thurai formatting, or metadata anomalies.

Any future normalization must be an explicit, separately tested transformation.

## 9. Deliberately Out of Scope for Version 1

- users
- conversations
- chat messages
- query embeddings
- temporary retrieval results
- HyDE outputs
- reranker scores
- LLM responses
- separate themes table
- separate Thinai table
- separate Thurai table
- independent dictionary table

These can be introduced through later schema versions when required.

## 10. Version 1 Implementation Order

```text
Golden Dataset
      ↓
Schema Specification v1  ← frozen
      ↓
SQLAlchemy Models
      ↓
Alembic Initial Migration
      ↓
Create PostgreSQL Tables
      ↓
Ingestion Pipeline
      ↓
Database Validation
      ↓
Embedding / Indexing Pipeline
```

**Schema Version:** `v1`  
**Status:** Frozen
