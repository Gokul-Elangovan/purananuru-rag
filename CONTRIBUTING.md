# Contributing to Purananuru RAG

Thank you for helping improve open-source Tamil & Sangam literature AI tooling!

## Development Setup

1. Review [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) to understand the database schema, query normalization, tri-stream hybrid retrieval, calibrated RRF fusion, and evaluation suites.
2. Create your Python environment and install dependencies:
   ```bash
   python -m venv backend/.venv
   # Windows: backend\.venv\Scripts\Activate.ps1
   # Linux/macOS: source backend/.venv/bin/activate
   pip install -r backend/requirements.txt
   ```
3. Copy `backend/.env.example` to `backend/.env` (never commit `.env` or API keys).
4. Start PostgreSQL 16 + `pgvector` and run setup:
   ```bash
   python setup.py
   ```

## Verification Before Opening a Pull Request

1. **Run the unit test suite**:
   ```bash
   python backend/scripts/run_all_tests.py
   ```
2. **Validate frontend JavaScript syntax**:
   ```bash
   node --check ui/js/config.js
   node --check ui/js/app.js
   ```
3. **Evaluate retrieval changes**: If you modify query processing, transliteration, RRF weights, gating, or reranking, benchmark against `data/evaluation_questions.json` and `data/thanglish_evaluation_dataset_25.json` to ensure no regressions in Recall@5, MRR, or Out-of-Scope rejection.
4. **Preserve datasets & theme**: Do not alter `data/Golden_Dataset.json` or `data/evaluation_questions.json` silently, and preserve the existing *Olai Suvadi* CSS color tokens in `ui/css/styles.css`.
5. **No secrets or large binaries**: Never commit `.env` files, logs, or `.mp4`/`.wav`/`.mp3` recordings.
