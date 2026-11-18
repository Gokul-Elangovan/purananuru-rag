"""Database package — exports SessionLocal, engine, get_db, and Base for compatibility."""
from app.database import SessionLocal, engine, get_db
from app.models.base import Base

__all__ = ["SessionLocal", "engine", "get_db", "Base"]
