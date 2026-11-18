"""
====================================================================================================
PURANANURU RAG - MASTER EXCEL TRACKER GENERATOR
====================================================================================================

PURPOSE:
    Generates the master technical documentation tracker docs/Purananuru_RAG_Master_Tracker.xlsx.
    Creates 5 formatted tabs with concise point-by-point data tables for easy scanning.

EXECUTION ROLE:
    [Setup & Ingestion Batch Script] - Documentation generator.
====================================================================================================
"""

import sys
from pathlib import Path

_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent
ROOT_DIR = PROJECT_ROOT
DOCS_DIR = ROOT_DIR / "docs"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


def create_master_tracker() -> Path:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    file_path = DOCS_DIR / "Purananuru_RAG_Master_Tracker.xlsx"

    wb = openpyxl.Workbook()
    # Remove default sheet
    wb.remove(wb.active)

    # Styling definitions
    header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    header_font = Font(name="Segoe UI", size=11, bold=True, color="FFFFFF")
    data_font = Font(name="Segoe UI", size=10, color="000000")
    bold_font = Font(name="Segoe UI", size=10, bold=True, color="000000")
    border_thin = Side(border_style="thin", color="D9D9D9")
    box_border = Border(left=border_thin, right=border_thin, top=border_thin, bottom=border_thin)

    # ----------------------------------------------------------------------------------------------
    # Tab 1: System Architecture & Data Flow
    # ----------------------------------------------------------------------------------------------
    ws1 = wb.create_sheet(title="System Architecture")
    ws1.views.sheetView[0].showGridLines = True

    ws1_headers = ["Layer Name", "Component / Module", "Primary Function & Data Flow", "Key Algorithms & Tech Stack"]
    ws1_data = [
        [
            "Single Entry Point",
            "run_pipeline.py",
            "• Unified entry point for interactive CLI Chatbot & API server execution\n• Eliminates running separate scripts step-by-step",
            "• argparse CLI router\n• Uvicorn ASGI host\n• SessionLocal DB manager",
        ],
        [
            "Web API Server",
            "FastAPI + CORSMiddleware (app/main.py)",
            "• REST endpoint hosting (POST /api/query, GET /health)\n• CORS handling for web clients",
            "• FastAPI ASGI Framework\n• Pydantic V2 Request/Response Models",
        ],
        [
            "Query Preprocessor V2",
            "QueryProcessor (app/rag/query_processing.py)",
            "• Unicode NFC normalization & zero-width space stripping\n• Script classification (Tamil/Latin/Mixed)\n• Thanglish marker identification",
            "• Unicode NFC Normalizer\n• Tamil/Latin Character Ratio Classifier\n• Keyword Pattern Matching",
        ],
        [
            "Thanglish Transliteration",
            "ThanglishTransliterationService (app/rag/thanglish_transliteration.py)",
            "• Converts Romanized Tamil into native Tamil script\n• Handles Sangam terms and out-of-vocabulary words",
            "• Sangam Domain Dictionary (Exact)\n• 3-Tier Syllabic Phonetic Rule Engine (OOV Fallback)",
        ],
        [
            "Hybrid Candidate Retrieval",
            "HybridRetrievalService (app/rag/hybrid_retrieval.py)",
            "• Fuses Dense Vector Search with Lexical Full-Text Search\n• Combines Top-50 candidates into unified rank list",
            "• Reciprocal Rank Fusion (RRF)\n• Score Normalization (0.7 Dense + 0.3 Lexical)",
        ],
        [
            "Dense Vector Search",
            "EmbeddingService + pgvector (app/rag/embedding.py)",
            "• Computes vector distance between query and verse chunks\n• Graceful AppLocker DLL fallback",
            "• BAAI/bge-m3 1024-dim Embeddings\n• Cosine Similarity (<=> distance)",
        ],
        [
            "Lexical Keyword Search",
            "PostgreSQL tsvector (app/rag/hybrid_retrieval.py)",
            "• Full-text keyword search over Tamil & English verse text\n• Automatic OR token fallback when AND query yields 0 rows",
            "• websearch_to_tsquery('simple')\n• plainto_tsquery OR fallback\n• ts_rank scoring",
        ],
        [
            "Relational Database",
            "PostgreSQL 16 + SQLAlchemy (app/database.py)",
            "• Stores books, verses, verse_embeddings, and glossary mappings\n• Transactional connection pool management",
            "• PostgreSQL 16 + pgvector\n• SQLAlchemy 2.0 ORM\n• Pure-Python pg8000 driver",
        ],
    ]

    # ----------------------------------------------------------------------------------------------
    # Tab 2: File Registry & Purpose
    # ----------------------------------------------------------------------------------------------
    ws2 = wb.create_sheet(title="File Registry & Purpose")
    ws2.views.sheetView[0].showGridLines = True

    ws2_headers = ["File Path", "Execution Role / Frequency", "Primary Purpose", "Techniques & Algorithms Used"]
    ws2_data = [
        ["run_pipeline.py", "[Production Entry Point]", "Single entry point runner for interactive CLI Chatbot & API Server", "argparse, Uvicorn ASGI, SessionLocal"],
        ["backend/app/main.py", "[Production Core Pipeline]", "FastAPI server application initialization & middleware setup", "FastAPI, CORS Middleware"],
        ["backend/app/database.py", "[Production Core Pipeline]", "Database connection engine & SQLAlchemy session management", "SQLAlchemy 2.0, pg8000 driver"],
        ["backend/app/config.py", "[Production Core Pipeline]", "System configuration & environment variable settings validator", "Pydantic V2 BaseSettings"],
        ["backend/app/api/router.py", "[Production Core Pipeline]", "REST API router exposing POST /api/query and GET /health", "FastAPI APIRouter, Pydantic Models"],
        ["backend/app/rag/query_processing.py", "[Production Core Pipeline]", "Query normalization, script detection & Thanglish orchestration", "Unicode NFC, Script Ratio Classifier"],
        ["backend/app/rag/thanglish_transliteration.py", "[Production Core Pipeline]", "Thanglish-to-Tamil script transliteration engine", "Sangam Dictionary, 3-Tier Syllabic Engine"],
        ["backend/app/rag/hybrid_retrieval.py", "[Production Core Pipeline]", "Dense vector + Lexical TSVECTOR hybrid search fusion", "Reciprocal Rank Fusion (RRF 0.7/0.3)"],
        ["backend/app/rag/embedding.py", "[Production Core Pipeline]", "Dense vector embedding generator with AppLocker fallback", "BGE-M3 Multilingual SentenceTransformer"],
        ["backend/app/rag/text_builder.py", "[Production Core Pipeline]", "Constructs unified metadata text strings for verse embedding", "Structured Metadata Concatenation"],
        ["backend/scripts/setup_and_ingestion/ingestion_dataset.py", "[Setup & Ingestion]", "Ingests 400 verses & 9,597 glossary entries into PostgreSQL", "JSON Schema Validation, NFC Normalization"],
        ["backend/scripts/setup_and_ingestion/generate_embeddings.py", "[Setup & Ingestion]", "Generates 1024-dim vector embeddings in batch mode", "Batch Encoding, pgvector Bulk Insert"],
        ["backend/scripts/setup_and_ingestion/analyze_dataset.py", "[Setup & Ingestion]", "Profiles dataset completeness, token distributions & counters", "Counter Frequency Analysis"],
        ["backend/scripts/evaluation/evaluate_hybrid_retrieval.py", "[Evaluation / Benchmark]", "Measures Recall@1, @5, @10, @50 for Hybrid Retrieval", "Recall@K Metric Calculation, Report Export"],
        ["backend/scripts/evaluation/diagnose_hybrid_retrieval.py", "[Evaluation / Benchmark]", "Deep diagnostic profiling on candidate selection & rank fusion", "Side-by-side Rank Diagnostics"],
        ["backend/scripts/evaluation/evaluate_retrieval.py", "[Evaluation / Benchmark]", "Measures Recall@K metrics for Dense Retrieval baseline", "Cosine Distance Recall Calculation"],
        ["backend/scripts/run_all_tests.py", "[Automated Test Runner]", "Discovers and executes all unit/integration tests in backend/tests/", "unittest TestLoader"],
    ]

    # ----------------------------------------------------------------------------------------------
    # Tab 3: Development Phases & Roadmap
    # ----------------------------------------------------------------------------------------------
    ws3 = wb.create_sheet(title="Development Roadmap")
    ws3.views.sheetView[0].showGridLines = True

    ws3_headers = ["Phase ID", "Phase Name", "Status", "Key Deliverables & Verification Metrics"]
    ws3_data = [
        ["Phase 1", "PostgreSQL 16 + pgvector Setup", "✅ Completed", "• 4 DB tables created (books, verses, verse_embeddings, verse_glossary_entries)\n• Alembic migration 0c96eb797aea active"],
        ["Phase 2", "Golden Dataset Ingestion & Normalization", "✅ Completed", "• 400 verses & 9,597 glossary entries stored\n• Unicode NFC & ZWNJ (U+200C) normalization applied"],
        ["Phase 3", "Dense Retrieval Baseline V1", "✅ Completed", "• BGE-M3 1024-dim dense vector cosine search\n• Recall@50 = 47.83% baseline established"],
        ["Phase 4", "Hybrid Retrieval V1 & Architecture Clean", "✅ Completed", "• 0.7 Dense + 0.3 TSVECTOR RRF fusion\n• Centralized logging (app.log) & reports isolation"],
        ["Phase 5", "Query Processing V2 & Thanglish Engine", "✅ Completed", "• 3-Tier Syllabic Phonetic Engine for Thanglish queries\n• TSVECTOR OR fallback search matching"],
        ["Phase 6", "Cross-Encoder Reranker (BGE-Reranker-V2)", "⏳ Upcoming", "• Rescore Top-50 candidates down to Top-5 high precision\n• Cross-attention semantic relevance scoring"],
        ["Phase 7", "Context Construction & Grounded Prompting", "⏳ Upcoming", "• Formatted Tamil/English context builder\n• Grounded Sangam domain prompt with citation rules"],
        ["Phase 8", "LLM Generator Integration (Ollama/Gemini)", "⏳ Upcoming", "• LLM response generation with exact verse citations [Verse 186]\n• REST API endpoint POST /api/generate"],
        ["Phase 9", "Citation Validation & Hallucination Guard", "⏳ Upcoming", "• Automated citation verification against retrieved context\n• Hallucination detection guardrails"],
    ]

    # ----------------------------------------------------------------------------------------------
    # Tab 4: Benchmark Metrics
    # ----------------------------------------------------------------------------------------------
    ws4 = wb.create_sheet(title="Benchmark Metrics")
    ws4.views.sheetView[0].showGridLines = True

    ws4_headers = ["Query Category", "Question Count", "Recall@1", "Recall@5", "Recall@10", "Recall@50", "Key Behavioral Findings"]
    ws4_data = [
        [
            "Tamil Exact Phrase Queries",
            "10 Questions",
            "90.00%",
            "90.00%",
            "90.00%",
            "90.00%",
            "• Native Tamil script queries (e.g., 'யாதும் ஊரே', 'முத்தீ') achieve 90% Recall@1 accuracy\n• TSVECTOR websearch locates exact stanzas instantly at Rank #1",
        ],
        [
            "Exact / Literary Terminology",
            "8 Questions",
            "0.00%",
            "12.50%",
            "25.00%",
            "62.50%",
            "• Technical Sangam terms (e.g. 'முந்நீர்', 'கண்ணி') retrieve target verses into Top 50 candidate pool\n• Requires Cross-Encoder reranking to elevate from Top 50 to Rank #1",
        ],
        [
            "Thanglish Transliterated Queries",
            "10 Questions",
            "0.00%",
            "10.00%",
            "10.00%",
            "30.00%",
            "• Thanglish Transliteration Engine converts Romanized queries ('yaadhum oorey') into Tamil script ('யாதும் ஊரே')\n• TSVECTOR OR fallback retrieves candidate verses into Top 50 pool",
        ],
        [
            "Thinai / Thurai Specific",
            "7 Questions",
            "0.00%",
            "0.00%",
            "0.00%",
            "28.57%",
            "• Poetic classification queries ('பாடாண் திணை', 'கையறுநிலை') retrieve target verses into candidate pool",
        ],
        [
            "English Conceptual Queries",
            "9 Questions",
            "0.00%",
            "0.00%",
            "11.11%",
            "22.22%",
            "• English thematic queries require Dense Vector Embeddings (BGE-M3) to bridge English-Tamil semantic gap",
        ],
        [
            "OVERALL BENCHMARK (50 Questions)",
            "44 In-Scope + 6 Out-of-Scope",
            "20.45%",
            "25.00%",
            "29.55%",
            "47.73%",
            "• Strong Candidate Pool Retrieval (Recall@50 = 47.73%)\n• Phase 6 Cross-Encoder Reranker will elevate candidate pool into Top 1-5 precision",
        ],
    ]


    # ----------------------------------------------------------------------------------------------
    # Tab 5: Test Suite Directory
    # ----------------------------------------------------------------------------------------------
    ws5 = wb.create_sheet(title="Test Suite Directory")
    ws5.views.sheetView[0].showGridLines = True

    ws5_headers = ["Test File Path", "Target Component", "Test Cases Included", "Pass Rate / Status"]
    ws5_data = [
        ["backend/tests/test_normalizer.py", "Text Normalizer", "Unicode NFC, ZWNJ stripping, whitespace collapsing, empty inputs", "✅ 100% Passed"],
        ["backend/tests/test_thanglish_transliteration.py", "Thanglish Engine", "Sangam dictionary exact matches, syllabic OOV converter, whitespace", "✅ 100% Passed"],
        ["backend/tests/test_query_processing.py", "Query Processor V2", "Script detection, Thanglish heuristics, empty query validation", "✅ 100% Passed"],
        ["backend/tests/test_models.py", "SQLAlchemy Models", "Book, Verse, VerseEmbedding, VerseGlossaryEntry models", "✅ 100% Passed"],
        ["backend/tests/test_api_query.py", "REST API Endpoint", "POST /api/query 200 OK, validation, JSON schema structure", "✅ 100% Passed"],
        ["backend/tests/test_hybrid.py", "Hybrid Search", "Dense + Lexical RRF scoring and candidate rank ordering", "✅ 100% Passed"],
        ["backend/tests/test_retrieval.py", "Dense Search", "Cosine similarity ranking and result mapping", "✅ 100% Passed"],
        ["backend/tests/smoke_test_api.py", "API Smoke Test", "Multi-query end-to-end integration verification", "✅ 100% Passed"],
    ]

    sheets_to_process = [
        (ws1, ws1_headers, ws1_data),
        (ws2, ws2_headers, ws2_data),
        (ws3, ws3_headers, ws3_data),
        (ws4, ws4_headers, ws4_data),
        (ws5, ws5_headers, ws5_data),
    ]

    for ws, headers, data in sheets_to_process:
        # Write Headers
        ws.append(headers)
        for col_num in range(1, len(headers) + 1):
            cell = ws.cell(row=1, column=col_num)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        # Write Data
        for row_data in data:
            ws.append(row_data)

        # Style Data Cells
        for row in range(2, len(data) + 2):
            for col in range(1, len(headers) + 1):
                cell = ws.cell(row=row, column=col)
                cell.font = data_font
                cell.border = box_border
                cell.alignment = Alignment(vertical="top", wrap_text=True)

        # Adjust Column Widths
        for col_num in range(1, len(headers) + 1):
            column_letter = get_column_letter(col_num)
            max_len = max(len(str(ws.cell(row=r, column=col_num).value or "")) for r in range(1, len(data) + 2))
            ws.column_dimensions[column_letter].width = min(max(max_len + 4, 18), 45)

    wb.save(file_path)
    return file_path


def main() -> None:
    path = create_master_tracker()
    print(f"Master Excel Tracker created successfully at: {path}")


if __name__ == "__main__":
    main()
