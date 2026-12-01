"""
====================================================================================================
PURANANURU RAG - DATABASE ENGINE & SESSION MANAGEMENT
====================================================================================================

PURPOSE:
    Provides PostgreSQL database connection pooling, SQLAlchemy engine initialization, and ORM
    session generators for the Purananuru RAG system.

EXECUTION ROLE:
    [Production Core Pipeline] - Database abstraction layer active across ingestion and query retrieval.

TECHNIQUES & ALGORITHMS:
    - SQLAlchemy 2.0 Engine & SessionMaker: Provides connection pool management with pre-ping validation.
    - Pure-Python Driver (pg8000 / psycopg): Supports native PostgreSQL connections across environment constraints.

HOW IT WORKS:
    1. Reads DATABASE_URL configuration setting from app.config.
    2. Instantiates SQLAlchemy connection engine with pool_pre_ping enabled.
    3. Configures SessionLocal factory with autoflush=False and expire_on_commit=False.
    4. Exposes get_db() dependency generator yielding transactional sessions.

LOGGING & ERROR TRACING:
    Logs engine initialization details (masked database target) to backend/logs/app.log.
====================================================================================================
"""

from collections.abc import Generator
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from .config import settings
from .utils.logger import get_logger

logger = get_logger(__name__)

logger.info(f"Initializing database engine for: {settings.database_url.split('@')[-1]}")

engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    pool_size=10,
    max_overflow=20,
    pool_recycle=1800,
    pool_timeout=15,
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
