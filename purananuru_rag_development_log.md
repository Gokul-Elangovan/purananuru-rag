# Purananuru RAG — Development Log

> Minimal chronological record of completed development work, issues resolved, techniques used, and the immediate next step.

---

# 01. Repository Foundation

## Completed
- Created private GitHub repository: `purananuru-rag`.
- Created project structure: `backend/`, `data/`, `docs/`, `frontend/`, `infrastructure/`, `tests/`.
- Created Python virtual environment for backend.
- Installed initial backend dependencies.
- Created `.gitignore`.
- Started development on `feature/project-foundation`.

## Development Activities
- Established feature-branch workflow.
- Prepared repository for incremental development and Git checkpoints.

## Issues / Resolution
- No blocking issue.

## Result
- Repository and backend development environment ready.

## Next Step
- Set up PostgreSQL + pgvector.

---

# 02. PostgreSQL + pgvector Setup

## Completed
- Added Docker Compose PostgreSQL configuration.
- Used PostgreSQL 16 with pgvector.
- Created persistent PostgreSQL Docker volume.
- Started container: `purananuru-postgres`.
- Configured database:
  - Database: `purananuru`
  - User: `purananuru`
  - Password: `purananuru_dev`
- Enabled and verified the `vector` extension.

## Development Activities
- Started PostgreSQL using Docker.
- Verified container health.
- Verified PostgreSQL connectivity and pgvector.

## Issues / Resolution

### Issue: Port 5432 conflict
- Windows already had another process using port `5432`.
- Docker PostgreSQL was mapped to host port `5433`.

### Resolution
```powershell
netstat -ano | findstr :5432
docker port purananuru-postgres
```

Confirmed:
```text
localhost:5433 → PostgreSQL container:5432
```

### Issue: `role "postgres" does not exist`
- The PostgreSQL cluster was initialized with the `purananuru` role rather than the default `postgres` role.

### Resolution
```powershell
docker exec -it purananuru-postgres psql -U purananuru -d purananuru -c "\du"
```

Confirmed role:
```text
purananuru
```

## Result
- PostgreSQL 16 + pgvector running successfully in Docker.

## Next Step
- Analyze the Golden Dataset and finalize the database schema.

---

# 03. Golden Dataset Analysis

## Completed
- Analyzed `data/Golden_Dataset.json`.
- Confirmed 400 verse records.
- Confirmed verse numbers `1–400`.
- Confirmed no duplicate or missing verse numbers.
- Analyzed field completeness and metadata variations.
- Counted word-by-word glossary entries.

## Development Activities
- Created and executed dataset analysis script.
- Checked required fields, verse numbering, poets, patrons, Thinai, Thurai, themes, key phrases, and glossary data.

## Verified Results
```text
Total verses:               400
Glossary entries:         9,597
Missing English glossary:     0
Missing Modern Tamil:      9,597
Missing Grammar:           9,597
```

## Data Decisions
- `poet`, `patron`, `thinai`, `thurai`, and `notes` remain nullable.
- Preserve source values without silent normalization.
- Store `themes` and `key_phrases` as JSONB.
- Normalize `word_by_word` into a separate glossary table.

## Result
- Dataset validated for Version 1 ingestion.

## Next Step
- Freeze Version 1 database schema.

---

# 04. Version 1 Database Schema

## Completed
- Created and approved the Version 1 database schema.
- Schema frozen before implementation.

## Tables
```text
books
verses
verse_glossary_entries
verse_embeddings
```

## Development Activities

### `books`
- Stores book-level metadata.
- Unique book name.

### `verses`
- Stores verse content and literary metadata.
- Unique `(book_id, verse_number)`.

### `verse_glossary_entries`
- Stores normalized word-by-word entries.
- Linked to verses.
- Cascade delete from verse.

### `verse_embeddings`
- Stores verse vectors.
- Uses `VECTOR(768)`.
- Unique `(verse_id, embedding_type, model_name)`.

## Result
- Version 1 schema frozen.

## Next Step
- Implement SQLAlchemy models and Alembic migration.

---

# 05. SQLAlchemy Database Layer

## Completed
Created:
```text
backend/app/models/base.py
backend/app/models/__init__.py
backend/app/models/book.py
backend/app/models/verse.py
backend/app/models/verse_glossary_entry.py
backend/app/models/verse_embedding.py
backend/app/config.py
backend/app/database.py
```

## Development Activities
- Implemented SQLAlchemy declarative base.
- Implemented Book, Verse, Glossary Entry, and Embedding models.
- Implemented relationships:
  - Book → Verses
  - Verse → Glossary Entries
  - Verse → Embeddings
- Implemented foreign keys and unique constraints.
- Implemented PostgreSQL JSONB fields.
- Implemented pgvector `Vector(768)`.
- Configured database access through `.env`.

## Result
- SQLAlchemy database layer implemented.

## Next Step
- Initialize Alembic and create the initial migration.

---

# 06. Alembic Migration + Table Creation

## Completed
- Initialized Alembic.
- Configured Alembic with SQLAlchemy metadata.
- Generated initial migration.
- Applied migration successfully.

## Command
```powershell
alembic upgrade head
```

## Verified Tables
```text
alembic_version
books
verses
verse_glossary_entries
verse_embeddings
```

## Development Activities
- Used migration-based schema creation.
- Verified tables through PostgreSQL `psql`.

## Result
- PostgreSQL Version 1 database structure created successfully.

## Next Step
- Ingest the Golden Dataset.

---

# 07. Golden Dataset Ingestion

## Completed
Created:
```text
backend/scripts/ingestion_dataset.py
```

Loaded the Golden Dataset into PostgreSQL.

## Development Activities
- Loaded JSON dataset.
- Validated required fields.
- Validated verse numbering.
- Created/found the Purananuru book.
- Inserted 400 verses.
- Converted `word_by_word` into glossary rows.
- Linked glossary entries to verses.
- Used database transactions.
- Added duplicate protection for reruns.

## Issue / Resolution

### Issue: `ModuleNotFoundError: No module named 'app'`
The script could not import:
```python
from app.database import SessionLocal
```

### Resolution
- Added the backend directory to Python's import path at script startup.
- This allowed direct execution from `backend/scripts/`.

## Verified Results
```text
books                    1
verses                 400
verse_glossary_entries 9597
verse_embeddings         0
```

## Result
- Golden Dataset successfully loaded into PostgreSQL.

## Next Step
- Generate embeddings for the 400 verses.

---

# 08. DBeaver Database Inspection

## Completed
- Installed DBeaver.
- Connected DBeaver to the Docker PostgreSQL database.

## Connection
```text
Host:     localhost
Port:     5433
Database: purananuru
Username: purananuru
```

## Development Activities
- Used DBeaver to inspect tables and stored data.
- Verified imported Tamil content.
- Used DBeaver as a visual database inspection and debugging tool.

## Result
- PostgreSQL data can be inspected through DBeaver.

## Next Step
- Start the embedding pipeline.

---

# 09. Embedding Pipeline — NEXT

## Objective
Generate semantic embeddings for the 400 verses stored in PostgreSQL.

## Planned Development Activities
1. Install `sentence-transformers` and `torch`.
2. Use `sentence-transformers/LaBSE`.
3. Build embedding text from:
   - title
   - original Tamil
   - Tamil explanation
   - English explanation
   - themes
   - key phrases
4. Generate one embedding per verse.
5. Store 768-dimensional vectors in `verse_embeddings`.
6. Record embedding type and model name.
7. Process verses in batches.
8. Verify 400 embeddings.
9. Verify vector dimension is 768.
10. Verify rerunning the script does not create duplicates.

## Target Result
```text
verse_embeddings = 400
dimension        = 768
model            = LaBSE
embedding_type   = verse
```

## Next Step After Embeddings
- Test pgvector similarity search.
- Verify Tamil/English semantic retrieval.
- Then implement hybrid retrieval.
