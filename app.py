"""
===============================================================================
PURANANURU RAG - SERVER
===============================================================================
Backend only. The UI lives in ./ui (HTML, CSS, JS) and is served as static
files, so you can change the design without touching this file.

Run from the project root:
    python app.py        ->  http://127.0.0.1:7861

API
    GET  /health               service & DB readiness probe
    GET  /api/config           available LLM providers
    GET  /api/thinais          canonical Thinai filters and counts
    GET  /api/dictionary       word-by-word Sangam glossary lookup
    GET  /api/verses/{num}     single verse with full glossary
    POST /api/chat             body: {message, provider, top_k, thinai}
                               streams newline-delimited JSON events:
                                 {"type":"meta","meta":{...}}
                                 {"type":"results","results":[...]}
                                 {"type":"notice","kind":"no_results|retrieval_only","text":"..."}
                                 {"type":"token","text":"..."}
                                 {"type":"error","text":"..."}
                                 {"type":"done"}
===============================================================================
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Iterator

# ---------------------------------------------------------------------------
# Path setup — backend/ must be on sys.path so `from app.*` imports work
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
UI_DIR = ROOT / "ui"

if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

if "app" in sys.modules and not hasattr(sys.modules["app"], "__path__"):
    del sys.modules["app"]

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

# ---------------------------------------------------------------------------
# Core imports
# ---------------------------------------------------------------------------

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database import SessionLocal, get_db
from app.rag.embedding import EmbeddingService
from app.rag.hybrid_retrieval import HybridRetrievalService
from app.rag.query_processing import QueryProcessor
from app.rag.reranker import RerankerService
from app.services.catalog import (
    get_database_health,
    get_verse_by_number,
    list_thinais,
    lookup_dictionary,
)
from app.utils.logger import get_logger

logger = get_logger(__name__)

try:
    from app.llm.llm_service import LLMService

    llm_service: LLMService | None = LLMService()
    logger.info("LLMService loaded. Available providers: %s", llm_service.get_available_providers())
except Exception as _llm_exc:  # noqa: BLE001
    logger.warning("LLMService not available (%s). Running in retrieval-only mode.", _llm_exc)
    llm_service = None

# ---------------------------------------------------------------------------
# Singleton services — loaded ONCE at startup
# ---------------------------------------------------------------------------

print("⏳ Loading embedding model (LaBSE)…")
_embedding_service = EmbeddingService()
print("✅ Embedding model ready.")

print("⏳ Loading reranker model (bge-reranker-v2-m3)…")
_reranker_service = RerankerService()
print("✅ Reranker ready.")

_query_processor = QueryProcessor()
print("✅ Query processor ready.")
print("🚀 All models loaded. Starting server…\n")


# ===========================================================================
# RETRIEVAL
# ===========================================================================

def retrieve(query: str, top_k: int = 5, thinai_filter: str | None = None) -> tuple[list[dict], dict]:
    """Run the full RAG pipeline and return retrieved verses and metadata."""

    db: Session = SessionLocal()
    try:
        processed = _query_processor.process(query)

        retrieval = HybridRetrievalService(db, _embedding_service, _reranker_service)

        effective_query = processed.transliterated_query or processed.normalized_query
        effective_thinai = thinai_filter.strip() if (thinai_filter and thinai_filter.strip()) else processed.extracted_thinai

        # Always pass normalized_query as `query` so dense pass 1 & fuzzy search retain clean original tokens
        results = retrieval.search(
            query=processed.normalized_query,
            transliterated_query=processed.transliterated_query,
            script_type=processed.script,
            top_k=top_k,
            poet=processed.extracted_author,
            thinai=effective_thinai,
            verse_number=processed.extracted_verse_number,
            lexical_expansion=processed.lexical_expansion,
            is_thanglish=processed.is_thanglish,
            verse_numbers=processed.extracted_verse_numbers,
            is_out_of_scope=processed.is_out_of_scope_domain,
        )

        meta = {
            "script": processed.script,
            "is_thanglish": processed.is_thanglish,
            "transliterated": processed.transliterated_query,
            "effective_query": effective_query,
            "extracted_author": processed.extracted_author,
            "extracted_thinai": effective_thinai,
            "extracted_verse_number": processed.extracted_verse_number,
            "extracted_verse_numbers": list(processed.extracted_verse_numbers),
            "is_out_of_scope": processed.is_out_of_scope_domain,
            "result_count": len(results),
        }

        return results, meta

    finally:
        db.close()


# ===========================================================================
# API
# ===========================================================================

PROVIDER_LABELS = {"claude": "Claude Haiku", "sarvam": "Sarvam AI"}

NO_RESULT_TEXT = (
    "நான் தேடினேன் — no relevant Purananuru verse found for this query. "
    "Please try rephrasing with more specific terms about Sangam literature."
)
RETRIEVAL_ONLY_TEXT = (
    "LLM analysis unavailable — running in retrieval-only mode. "
    "Configure ANTHROPIC_API_KEY or SARVAM_AI_API_KEY to enable AI explanations."
)


class ChatRequest(BaseModel):
    message: str = Field(..., max_length=1000)
    provider: str = "auto"
    top_k: int = Field(3, ge=1, le=5)
    thinai: str | None = Field(default=None, max_length=100)


def _json_default(o):
    """numpy / Decimal scalars -> plain Python numbers (value preserved); anything else -> str."""
    if hasattr(o, "item"):
        try:
            return o.item()
        except Exception:  # noqa: BLE001
            pass
    return str(o)


def _line(event: dict) -> str:
    return json.dumps(event, ensure_ascii=False, default=_json_default) + "\n"


def _public(verse: dict) -> dict:
    """Forward EVERY field the backend returned (so the UI can show every score
    exactly as computed), minus embedding vectors and other large arrays."""
    return {
        k: v for k, v in verse.items()
        if "embedding" not in k.lower() and not (isinstance(v, (list, tuple)) and len(v) > 64)
    }


def _chat_events(req: ChatRequest) -> Iterator[str]:
    message = req.message.strip()
    if not message:
        yield _line({"type": "done"})
        return

    logger.info(
        "Incoming chat query: %r (requested provider: %s, top_k: %d, thinai: %s)",
        message,
        req.provider,
        req.top_k,
        req.thinai,
    )

    try:
        t0 = time.perf_counter()
        results, meta = retrieve(message, top_k=req.top_k, thinai_filter=req.thinai)
        elapsed = time.perf_counter() - t0
        logger.info(
            "Retrieval completed in %.3fs: retrieved %d verses (script=%s, extracted_verse=%s, oos=%s)",
            elapsed,
            len(results),
            meta.get("script"),
            meta.get("extracted_verse_number"),
            meta.get("is_out_of_scope"),
        )
    except ValueError as e:
        logger.warning("Query validation error: %s", e)
        yield _line({"type": "error", "text": str(e)})
        yield _line({"type": "done"})
        return
    except Exception as e:  # noqa: BLE001
        logger.exception("Retrieval pipeline failure: %s", e)
        yield _line({"type": "error", "text": "Could not search the verse database right now. Please try again shortly."})
        yield _line({"type": "done"})
        return

    if not results:
        logger.info("Retrieval returned zero candidates for query: %r", message)
        yield _line({"type": "meta", "meta": meta})
        yield _line({"type": "notice", "kind": "no_results", "text": NO_RESULT_TEXT})
        yield _line({"type": "done"})
        return

    yield _line({"type": "meta", "meta": meta})
    yield _line({"type": "results", "results": [_public(v) for v in results]})

    if llm_service is None or not llm_service.get_available_providers():
        logger.info("No LLM providers available; serving retrieval-only response.")
        yield _line({"type": "notice", "kind": "retrieval_only", "text": RETRIEVAL_ONLY_TEXT})
        yield _line({"type": "done"})
        return

    try:
        verse_nums = [v.get("verse_number", "N/A") for v in results]
        logger.info("Starting LLM stream for verses %s (provider=%s)", verse_nums, req.provider)
        token_count = 0
        # Pass ALL retrieved top_k verses + query_meta so multi-verse themes & Thanglish style stay grounded
        for token in llm_service.generate_stream(message, results, provider=req.provider, query_meta=meta):
            token_count += 1
            yield _line({"type": "token", "text": token})
        logger.info("LLM stream completed successfully (%d tokens emitted)", token_count)
    except Exception as e:  # noqa: BLE001
        err_msg = str(e)
        logger.exception("LLM generation stream failed: %s", err_msg)

        if "invalid x-api-key" in err_msg or "authentication_error" in err_msg or "HTTP 401" in err_msg:
            user_notice = (
                "Claude API Authentication Error (HTTP 401): The provided Anthropic API key is invalid or expired. "
                "Please update ANTHROPIC_API_KEY in backend/.env, or select 'Sarvam AI' from the model dropdown."
            )
        elif "rate_limit" in err_msg or "HTTP 429" in err_msg:
            user_notice = (
                "API Rate Limit Exceeded (HTTP 429): Quota exhausted. Please try again shortly or switch providers."
            )
        else:
            user_notice = (
                "Generation error occurred while contacting the LLM provider. "
                "Please try again or switch providers."
            )

        yield _line({"type": "error", "text": user_notice})

    yield _line({"type": "done"})


api = FastAPI(title="Purananuru RAG", docs_url=None, redoc_url=None)

_allowed_origins = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "http://127.0.0.1:7861,http://localhost:7861").split(",")
    if o.strip()
]
api.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@api.get("/health")
def health(db: Session = Depends(get_db)) -> dict:
    try:
        db_info = get_database_health(db)
        return {
            "status": "ok",
            **db_info,
            "embedding_model_loaded": bool(_embedding_service.is_available),
            "reranker_loaded": bool(_reranker_service.is_available),
            "llm_providers": llm_service.get_available_providers() if llm_service else [],
        }
    except Exception as exc:
        logger.error("Health endpoint DB failure: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection unavailable",
        )


@api.get("/api/config")
def get_config() -> dict:
    keys = llm_service.get_available_providers() if llm_service else []
    providers = [{"key": k, "label": PROVIDER_LABELS[k]} for k in keys if k in PROVIDER_LABELS]
    return {"providers": providers}


@api.get("/api/thinais")
def get_thinais(db: Session = Depends(get_db)) -> dict:
    return {"thinais": list_thinais(db)}


@api.get("/api/dictionary")
def get_dictionary(
    q: str = Query(..., min_length=1, max_length=200),
    limit: int = Query(20, ge=1, le=50),
    db: Session = Depends(get_db),
) -> dict:
    entries = lookup_dictionary(
        db,
        q,
        limit=limit,
        transliterator=_query_processor.transliteration_service,
    )
    return {"query": q, "count": len(entries), "entries": entries}


@api.get("/api/verses/{verse_number}")
def get_verse(verse_number: int, db: Session = Depends(get_db)) -> dict:
    if verse_number < 1 or verse_number > 400:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Verse number must be between 1 and 400.")
    verse = get_verse_by_number(db, verse_number)
    if verse is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Verse {verse_number} not found.")
    return verse


@api.post("/api/chat")
def chat(req: ChatRequest) -> StreamingResponse:
    return StreamingResponse(
        _chat_events(req),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


# Static UI last, so /api/* routes win
api.mount("/", StaticFiles(directory=UI_DIR, html=True), name="ui")


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "7861"))
    print("\n" + "=" * 60)
    print("📜 Purananuru RAG is running!")
    print(f"👉 Open in your browser: http://{host}:{port}")
    print("=" * 60 + "\n", flush=True)
    uvicorn.run(api, host=host, port=port, log_level="warning")
