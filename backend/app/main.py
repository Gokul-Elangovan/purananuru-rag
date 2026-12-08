"""
====================================================================================================
PURANANURU RAG - FASTAPI SERVER APPLICATION ENTRYPOINT
====================================================================================================

PURPOSE:
    Primary ASGI web application entry point hosting the Purananuru RAG FastAPI REST service.
    Exposes API routes for query processing and retrieval pipeline execution.

EXECUTION ROLE:
    [Production Core Pipeline] - Runs as the primary web application server.

TECHNIQUES & ALGORITHMS:
    - FastAPI ASGI Web Framework: Provides asynchronous request routing and OpenAPI spec generation.
    - CORS Middleware: Enables cross-origin request handling for web clients.

HOW IT WORKS:
    1. Initializes FastAPI application instance with title and metadata.
    2. Attaches CORS middleware allowing all origins and HTTP methods.
    3. Includes API router with /api prefix for RAG query endpoints.
    4. Provides /health endpoint for service health check probes.
    5. Starts Uvicorn server automatically when run directly.

LOGGING & ERROR TRACING:
    Logs server startup, shutdown, and route mounting to backend/logs/app.log.
====================================================================================================
"""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Ensure backend folder is in sys.path when executed directly
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from app.api.router import router as api_router
from app.database import SessionLocal
from app.services.catalog import get_database_health
from app.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("🚀 Purananuru RAG FastAPI application startup complete. API router mounted at /api.")
    yield
    logger.info("🛑 Purananuru RAG FastAPI application shutting down.")


app = FastAPI(
    title="Purananuru RAG API",
    version="0.1.0",
    lifespan=lifespan,
)

_allowed_origins = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "http://127.0.0.1:7861,http://localhost:7861").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

app.include_router(api_router, prefix="/api")


@app.get("/health")
def health_check():
    db = SessionLocal()
    try:
        db_info = get_database_health(db)
        return {"status": "ok", **db_info}
    except Exception as exc:
        logger.error("Health check failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable",
        )
    finally:
        db.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)