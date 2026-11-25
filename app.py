"""
===============================================================================
PURANANURU RAG - SERVER
===============================================================================
Backend only. The UI lives in ./ui (HTML, CSS, JS) and is served as static
files, so you can change the design without touching this file.

Run from the project root:
    python app.py        ->  http://127.0.0.1:7860

API
    GET  /api/config   available LLM providers
    POST /api/chat     body: {message, provider, top_k}
                       streams newline-delimited JSON events:
                         {"type":"meta","meta":{...}}
                         {"type":"results","results":[...]}
                         {"type":"notice","kind":"no_results|retrieval_only","text":"..."}
                         {"type":"token","text":"..."}
                         {"type":"error","text":"..."}
                         {"type":"done"}

Requirements: fastapi, uvicorn (both already installed with gradio),
sqlalchemy, sentence-transformers, FlagEmbedding, requests, pydantic-settings,
anthropic (optional)
===============================================================================
"""

from __future__ import annotations

import json
import os
import sys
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
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.rag.query_processing import QueryProcessor
from app.rag.hybrid_retrieval import HybridRetrievalService
from app.rag.embedding import EmbeddingService
from app.rag.reranker import RerankerService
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
# RETRIEVAL (unchanged)
# ===========================================================================

def retrieve(query: str, top_k: int = 5) -> tuple[list[dict], dict]:
    """Run the full RAG pipeline and return retrieved verses and metadata."""

    db: Session = SessionLocal()
    try:
        processed = _query_processor.process(query)

        retrieval = HybridRetrievalService(db, _embedding_service, _reranker_service)

        effective_query = processed.transliterated_query or processed.normalized_query

        results = retrieval.search(
            effective_query,
            transliterated_query=processed.transliterated_query,
            script_type=processed.script,
            top_k=top_k,
            poet=processed.extracted_author,
            thinai=processed.extracted_thinai,
            verse_number=processed.extracted_verse_number,
            lexical_expansion=processed.lexical_expansion,
        )

        meta = {
            "script": processed.script,
            "is_thanglish": processed.is_thanglish,
            "transliterated": processed.transliterated_query,
            "effective_query": effective_query,
            "extracted_author": processed.extracted_author,
            "extracted_thinai": processed.extracted_thinai,
            "extracted_verse_number": processed.extracted_verse_number,
            "result_count": len(results),
        }

        return results, meta

    finally:
        db.close()


# ===========================================================================
# API
# ===========================================================================

PROVIDER_LABELS = {"claude": "Claude Haiku", "sarvam": "Sarvam AI"}

VERSE_FIELDS = [
    "verse_number", "title", "thinai", "thurai", "text_original",
    "explanation_english", "explanation_tamil",
    "hybrid_score", "norm_dense_score", "norm_lexical_score",
]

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

    logger.info("Incoming chat query: %r (requested provider: %s, top_k: %d)", message, req.provider, req.top_k)

    try:
        import time
        t0 = time.perf_counter()
        results, meta = retrieve(message, top_k=req.top_k)
        elapsed = time.perf_counter() - t0
        logger.info(
            "Retrieval completed in %.3fs: retrieved %d verses (script=%s, detected_verse=%s)",
            elapsed,
            len(results),
            meta.get("script"),
            meta.get("detected_verse_number"),
        )
    except ValueError as e:
        logger.warning("Query validation error: %s", e)
        yield _line({"type": "error", "text": str(e)})
        yield _line({"type": "done"})
        return
    except Exception as e:  # noqa: BLE001
        logger.exception("Retrieval pipeline failure: %s", e)
        yield _line({"type": "error", "text": f"Retrieval error: {e}"})
        yield _line({"type": "done"})
        return

    if not results:
        logger.info("Retrieval returned zero candidates for query: %r", message)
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
        top_verse = results[0]
        verse_num = top_verse.get("verse_number", "N/A")
        logger.info("Starting LLM stream for verse %s (provider=%s)", verse_num, req.provider)
        token_count = 0
        for token in llm_service.generate_stream(message, top_verse, provider=req.provider):
            token_count += 1
            yield _line({"type": "token", "text": token})
        logger.info("LLM stream completed successfully (%d tokens emitted)", token_count)
    except Exception as e:  # noqa: BLE001
        err_msg = str(e)
        logger.exception("LLM generation stream failed: %s", err_msg)
        
        # User-friendly explanation based on exact root cause
        if "invalid x-api-key" in err_msg or "authentication_error" in err_msg or "HTTP 401" in err_msg:
            user_notice = (
                "⚠️ Claude API Authentication Error (HTTP 401): The provided Anthropic API key is invalid or expired. "
                "Please update ANTHROPIC_API_KEY in backend/.env, or select 'Sarvam AI' from the model dropdown."
            )
        elif "rate_limit" in err_msg or "HTTP 429" in err_msg:
            user_notice = (
                "⚠️ API Rate Limit Exceeded (HTTP 429): Quota exhausted. Please try again shortly or switch providers."
            )
        else:
            user_notice = f"Generation error: {e}"

        yield _line({"type": "error", "text": user_notice})

    yield _line({"type": "done"})


api = FastAPI(title="Purananuru RAG", docs_url=None, redoc_url=None)


@api.get("/api/config")
def get_config() -> dict:
    keys = llm_service.get_available_providers() if llm_service else []
    providers = [{"key": k, "label": PROVIDER_LABELS[k]} for k in keys if k in PROVIDER_LABELS]
    return {"providers": providers}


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
    print("\n" + "=" * 60)
    print("📜 Purananuru RAG is running!")
    print("👉 Open in your browser: http://127.0.0.1:7861")
    print("=" * 60 + "\n", flush=True)
    uvicorn.run(api, host="127.0.0.1", port=7861, log_level="warning")
