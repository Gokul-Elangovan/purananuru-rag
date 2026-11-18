"""
====================================================================================================
PURANANURU RAG - REORGANIZATION AND RESTORATION SCRIPT (FULL SUITE)
====================================================================================================
Restores all deleted tracked files from Git HEAD, places them into the required
clean folder structure, preserves legacy copies, creates compatibility exports,
and ensures robust dynamic path resolution across all directories and execution contexts.
====================================================================================================
"""

import os
import re
import sys
import subprocess
import py_compile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"

def get_git(git_rel_path: str) -> str:
    res = subprocess.run(
        ["git", "show", f"HEAD:{git_rel_path}"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        errors="replace",
    )
    if res.returncode != 0:
        raise RuntimeError(f"Error reading {git_rel_path} from HEAD: {res.stderr}")
    return res.stdout

def adapt_code(code: str) -> str:
    """Make path resolution dynamic so scripts work regardless of directory depth."""
    # Pattern 1: Path(__file__).resolve().parents[...] / "data"
    code = re.sub(
        r'Path\(__file__\)\.resolve\(\)\.parents\[\d+\]\s*/\s*"data"',
        'PROJECT_ROOT / "data"',
        code
    )

    # Pattern 2: BACKEND_DIR = Path(__file__).resolve().parents[...]
    code = re.sub(
        r'BACKEND_DIR\s*=\s*Path\(__file__\)\.resolve\(\)\.parents\[\d+\]',
        '_current_file = Path(__file__).resolve()\nBACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])\nPROJECT_ROOT = BACKEND_DIR.parent',
        code
    )

    # Pattern 3: (ROOT_DIR|REPO_ROOT|PROJECT_ROOT) = Path(__file__).resolve().parents[...]
    code = re.sub(
        r'(?:ROOT_DIR|REPO_ROOT|PROJECT_ROOT)\s*=\s*Path\(__file__\)\.resolve\(\)\.parents\[\d+\]',
        '_current_file = Path(__file__).resolve()\nBACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])\nPROJECT_ROOT = BACKEND_DIR.parent',
        code
    )

    # Ensure ROOT_DIR / REPO_ROOT aliases exist if referenced in the file
    if 'ROOT_DIR' in code and 'ROOT_DIR =' not in code:
        code = code.replace('PROJECT_ROOT = BACKEND_DIR.parent', 'PROJECT_ROOT = BACKEND_DIR.parent\nROOT_DIR = PROJECT_ROOT')
    if 'REPO_ROOT' in code and 'REPO_ROOT =' not in code:
        code = code.replace('PROJECT_ROOT = BACKEND_DIR.parent', 'PROJECT_ROOT = BACKEND_DIR.parent\nREPO_ROOT = PROJECT_ROOT')

    return code

def save_and_verify(target_path: Path, content: str):
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(content, encoding="utf-8")
    try:
        py_compile.compile(str(target_path), doraise=True)
        print(f"  [OK] Compiled: {target_path.relative_to(ROOT)}")
    except Exception as e:
        print(f"  [ERROR] Failed compiling {target_path.relative_to(ROOT)}: {e}")
        raise

def main():
    print("Beginning safe restoration and reorganization...\n")

    # ------------------------------------------------------------------------
    # 1. APP: Schemas & Services
    # ------------------------------------------------------------------------
    print("1. App - Schemas and Services packages...")
    schemas_query_code = '''"""
Pydantic schemas for Purananuru RAG query and response models.
"""

from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    query: str = Field(..., description="User search query string.")

    @field_validator("query")
    @classmethod
    def query_must_not_be_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Query cannot be empty or whitespace-only.")
        return v


class QueryProcessedInfo(BaseModel):
    original: str
    normalized: str
    script: str
    is_thanglish: bool
    transliterated: str | None = None
    extracted_author: str | None = None
    extracted_thinai: str | None = None


class RetrievalInfo(BaseModel):
    method: str = "hybrid"
    candidate_count: int


class VerseResultItem(BaseModel):
    verse_id: int
    verse_number: int
    title: str
    text_original: str
    explanation_tamil: str
    explanation_english: str
    thinai: str | None = None
    thurai: str | None = None
    similarity: float
    dense_rank: int | None = None
    lexical_rank: int | None = None
    lexical_score: float | None = None
    norm_dense_score: float
    norm_lexical_score: float
    hybrid_score: float


class QueryResponse(BaseModel):
    query: QueryProcessedInfo
    retrieval: RetrievalInfo
    results: list[VerseResultItem]
'''
    save_and_verify(BACKEND / "app" / "schemas" / "query.py", schemas_query_code)

    schemas_init_code = '''"""Pydantic schemas package."""

from app.schemas.query import (
    QueryRequest,
    QueryProcessedInfo,
    RetrievalInfo,
    VerseResultItem,
    QueryResponse,
)

__all__ = [
    "QueryRequest",
    "QueryProcessedInfo",
    "RetrievalInfo",
    "VerseResultItem",
    "QueryResponse",
]
'''
    save_and_verify(BACKEND / "app" / "schemas" / "__init__.py", schemas_init_code)

    services_init_code = '''"""Services package exposing application services."""

from app.rag.hybrid_retrieval import HybridRetrievalService
from app.rag.retrieval import RetrievalService
from app.rag.query_processing import QueryProcessor
from app.rag.embedding import EmbeddingService
from app.rag.reranker import RerankerService
from app.llm.llm_service import LLMService

__all__ = [
    "HybridRetrievalService",
    "RetrievalService",
    "QueryProcessor",
    "EmbeddingService",
    "RerankerService",
    "LLMService",
]
'''
    save_and_verify(BACKEND / "app" / "services" / "__init__.py", services_init_code)

    # ------------------------------------------------------------------------
    # 2. DATA PIPELINE: Ingestion
    # ------------------------------------------------------------------------
    print("2. Data Pipeline - Ingestion...")
    raw_ingest = get_git("backend/scripts/initialization/ingestion_dataset.py")
    save_and_verify(
        BACKEND / "scripts" / "data_pipeline" / "ingestion" / "ingestion_dataset.py",
        adapt_code(raw_ingest),
    )
    save_and_verify(
        BACKEND / "scripts" / "data_pipeline" / "ingestion" / "ingest.py",
        adapt_code(raw_ingest),
    )

    # ------------------------------------------------------------------------
    # 3. DATA PIPELINE: Embeddings
    # ------------------------------------------------------------------------
    print("3. Data Pipeline - Embeddings...")
    raw_emb = get_git("backend/scripts/initialization/generate_embeddings.py")
    save_and_verify(
        BACKEND / "scripts" / "data_pipeline" / "embeddings" / "generate_embeddings.py",
        adapt_code(raw_emb),
    )

    # ------------------------------------------------------------------------
    # 4. DATA PIPELINE: Dataset Processing
    # ------------------------------------------------------------------------
    print("4. Data Pipeline - Dataset Processing...")
    raw_analyze = get_git("backend/scripts/initialization/analyze_dataset.py")
    save_and_verify(
        BACKEND / "scripts" / "data_pipeline" / "dataset_processing" / "analyze_dataset.py",
        adapt_code(raw_analyze),
    )

    # ------------------------------------------------------------------------
    # 5. DATA PIPELINE: Legacy Originals
    # ------------------------------------------------------------------------
    print("5. Data Pipeline - Legacy Copies...")
    raw_tracker = get_git("backend/scripts/initialization/generate_master_tracker_excel.py")
    raw_expand = get_git("backend/scripts/initialization/expand_evaluation_questions.py")
    save_and_verify(
        BACKEND / "scripts" / "data_pipeline" / "legacy" / "ingestion_dataset.py",
        adapt_code(raw_ingest),
    )
    save_and_verify(
        BACKEND / "scripts" / "data_pipeline" / "legacy" / "generate_embeddings.py",
        adapt_code(raw_emb),
    )
    save_and_verify(
        BACKEND / "scripts" / "data_pipeline" / "legacy" / "analyze_dataset.py",
        adapt_code(raw_analyze),
    )
    save_and_verify(
        BACKEND / "scripts" / "data_pipeline" / "legacy" / "expand_evaluation_questions.py",
        adapt_code(raw_expand),
    )
    save_and_verify(
        BACKEND / "scripts" / "data_pipeline" / "legacy" / "generate_master_tracker_excel.py",
        adapt_code(raw_tracker),
    )

    # ------------------------------------------------------------------------
    # 6. EVALUATION: Dataset Builders & Validators
    # ------------------------------------------------------------------------
    print("6. Evaluation - Builders, Validators & Legacy...")
    save_and_verify(
        BACKEND / "scripts" / "evaluation" / "dataset_builders" / "expand_evaluation_questions.py",
        adapt_code(raw_expand),
    )
    p_build200 = BACKEND / "scripts" / "evaluation" / "build_evaluation_questions_200.py"
    if p_build200.exists():
        build200_content = adapt_code(p_build200.read_text(encoding="utf-8"))
        save_and_verify(
            BACKEND / "scripts" / "evaluation" / "dataset_builders" / "build_evaluation_questions_200.py",
            build200_content,
        )
        save_and_verify(
            BACKEND / "scripts" / "evaluation" / "legacy" / "build_evaluation_questions_200.py",
            build200_content,
        )
    p_val200 = BACKEND / "scripts" / "evaluation" / "validate_evaluation_questions_200.py"
    if p_val200.exists():
        save_and_verify(
            BACKEND / "scripts" / "evaluation" / "validators" / "validate_evaluation_questions_200.py",
            adapt_code(p_val200.read_text(encoding="utf-8")),
        )
    save_and_verify(
        BACKEND / "scripts" / "evaluation" / "legacy" / "expand_evaluation_questions.py",
        adapt_code(raw_expand),
    )

    # ------------------------------------------------------------------------
    # 7. REPORTING: Excel & Print Utilities
    # ------------------------------------------------------------------------
    print("7. Reporting Utilities...")
    save_and_verify(
        BACKEND / "scripts" / "reporting" / "generate_master_tracker_excel.py",
        adapt_code(raw_tracker),
    )
    raw_print_rep = get_git("backend/scripts/print_report.py")
    save_and_verify(
        BACKEND / "scripts" / "reporting" / "print_report.py",
        adapt_code(raw_print_rep),
    )

    # ------------------------------------------------------------------------
    # 8. QUALITY: Test Runner
    # ------------------------------------------------------------------------
    print("8. Quality Utilities...")
    raw_run_all = get_git("backend/scripts/run_all_tests.py")
    save_and_verify(
        BACKEND / "scripts" / "quality" / "run_all_tests.py",
        adapt_code(raw_run_all),
    )

    # ------------------------------------------------------------------------
    # 9. DIAGNOSTICS: In tests/diagnostics and scripts/diagnostics
    # ------------------------------------------------------------------------
    print("9. Diagnostics Utilities...")
    diag_files = [
        "analyze_tamil_query_signals.py",
        "diagnose_english_conceptual_retrieval.py",
        "diagnose_hybrid_retrieval.py",
        "diagnose_tamil_casual_retrieval.py",
    ]
    for df in diag_files:
        content = adapt_code(get_git(f"backend/tests/{df}"))
        save_and_verify(BACKEND / "tests" / "diagnostics" / df, content)
        save_and_verify(BACKEND / "scripts" / "diagnostics" / df, content)

    # ------------------------------------------------------------------------
    # 10. EXPERIMENTS: In tests/experiments and scripts/experiments
    # ------------------------------------------------------------------------
    print("10. Experiments Utilities...")
    exp_files = [
        "experiment_english_fusion_weights.py",
        "experiment_tamil_casual_fusion_weights.py",
        "experiment_tamil_exact_fusion_weights.py",
    ]
    for ef in exp_files:
        content = adapt_code(get_git(f"backend/tests/{ef}"))
        save_and_verify(BACKEND / "tests" / "experiments" / ef, content)
        save_and_verify(BACKEND / "scripts" / "experiments" / ef, content)

    # ------------------------------------------------------------------------
    # 11. UNIT TESTS: In tests/unit/
    # ------------------------------------------------------------------------
    print("11. Unit Tests...")
    unit_files = [
        "test_api_query.py",
        "test_models.py",
        "test_normalizer.py",
        "test_query_processing.py",
        "test_thanglish_transliteration.py",
    ]
    for uf in unit_files:
        content = adapt_code(get_git(f"backend/tests/{uf}"))
        save_and_verify(BACKEND / "tests" / "unit" / uf, content)

    # ------------------------------------------------------------------------
    # 12. INTEGRATION TESTS: In tests/integration/
    # ------------------------------------------------------------------------
    print("12. Integration Tests...")
    integ_files = [
        "smoke_test_api.py",
        "test_hybrid.py",
        "test_retrieval.py",
        "test_sarvam.py",
    ]
    for it in integ_files:
        content = adapt_code(get_git(f"backend/tests/{it}"))
        save_and_verify(BACKEND / "tests" / "integration" / it, content)

    # ------------------------------------------------------------------------
    # 13. EVALUATION TESTS: In tests/eval/
    # ------------------------------------------------------------------------
    print("13. Evaluation Tests...")
    eval_files = [
        "comprehensive_eval.py",
        "evaluate_hybrid_retrieval.py",
        "evaluate_retrieval.py",
    ]
    for ev in eval_files:
        content = adapt_code(get_git(f"backend/tests/{ev}"))
        save_and_verify(BACKEND / "tests" / "eval" / ev, content)

    # ------------------------------------------------------------------------
    # 14. LEGACY TESTS: In tests/legacy/ (All original tests preserved)
    # ------------------------------------------------------------------------
    print("14. Legacy Tests Preserved...")
    all_original_tests = (
        unit_files + integ_files + eval_files + diag_files + exp_files
    )
    for tf in all_original_tests:
        content = adapt_code(get_git(f"backend/tests/{tf}"))
        save_and_verify(BACKEND / "tests" / "legacy" / tf, content)

    # ------------------------------------------------------------------------
    # 15. SHIMS / FORWARDERS in root of scripts/
    # ------------------------------------------------------------------------
    print("15. Creating backward-compatible forwarders in backend/scripts/...")
    shims = {
        "analyze_dataset.py": "data_pipeline/dataset_processing/analyze_dataset.py",
        "generate_embeddings.py": "data_pipeline/embeddings/generate_embeddings.py",
        "ingest.py": "data_pipeline/ingestion/ingest.py",
        "expand_evaluation_questions.py": "evaluation/dataset_builders/expand_evaluation_questions.py",
        "print_report.py": "reporting/print_report.py",
        "run_all_tests.py": "quality/run_all_tests.py",
    }
    for shim_file, target_rel in shims.items():
        shim_code = f'''"""Backward-compatibility shim redirecting to scripts/{target_rel}."""
import runpy
from pathlib import Path

target = Path(__file__).resolve().parent / "{target_rel}"
runpy.run_path(str(target), run_name="__main__")
'''
        save_and_verify(BACKEND / "scripts" / shim_file, shim_code)

    # ------------------------------------------------------------------------
    # 16. __init__.py markers
    # ------------------------------------------------------------------------
    print("16. Ensuring __init__.py files exist across packages...")
    init_dirs = [
        BACKEND / "scripts",
        BACKEND / "scripts" / "data_pipeline",
        BACKEND / "scripts" / "data_pipeline" / "ingestion",
        BACKEND / "scripts" / "data_pipeline" / "embeddings",
        BACKEND / "scripts" / "data_pipeline" / "dataset_processing",
        BACKEND / "scripts" / "data_pipeline" / "legacy",
        BACKEND / "scripts" / "evaluation",
        BACKEND / "scripts" / "evaluation" / "dataset_builders",
        BACKEND / "scripts" / "evaluation" / "validators",
        BACKEND / "scripts" / "evaluation" / "legacy",
        BACKEND / "scripts" / "reporting",
        BACKEND / "scripts" / "diagnostics",
        BACKEND / "scripts" / "experiments",
        BACKEND / "scripts" / "quality",
        BACKEND / "tests",
        BACKEND / "tests" / "unit",
        BACKEND / "tests" / "integration",
        BACKEND / "tests" / "eval",
        BACKEND / "tests" / "diagnostics",
        BACKEND / "tests" / "experiments",
        BACKEND / "tests" / "legacy",
    ]
    for d in init_dirs:
        d.mkdir(parents=True, exist_ok=True)
        init_file = d / "__init__.py"
        if not init_file.exists():
            init_file.write_text('"""Package marker."""\n', encoding="utf-8")

    print("\nAll files successfully restored, reorganized, and compiled!")

if __name__ == "__main__":
    main()
