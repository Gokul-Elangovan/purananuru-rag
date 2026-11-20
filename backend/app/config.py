"""
====================================================================================================
PURANANURU RAG - SYSTEM CONFIGURATION & ENVIRONMENT SETTINGS
====================================================================================================

PURPOSE:
    Loads and validates system environment variables using Pydantic BaseSettings.

EXECUTION ROLE:
    [Production Core Pipeline] - System configuration settings provider.

TECHNIQUES & ALGORITHMS:
    - Pydantic Settings V2: Enforces type validation and default environment fallback parsing.

HOW IT WORKS:
    1. Resolves backend root directory path dynamically.
    2. Reads environment parameters from backend/.env configuration file.
    3. Validates database connection string (database_url).

LOGGING & ERROR TRACING:
    Logs configuration loading failures via Pydantic ValidationError.
====================================================================================================
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    database_url: str

    # Optional LLM / API keys
    anthropic_api_key: str | None = None
    sarvam_ai_api_key: str | None = None
    jina_api_key: str | None = None

    # Gemini Interactions API key — the .env uses mixed-case "Gemini_API_Key";
    # pydantic-settings matches env vars case-insensitively, so this works.
    gemini_api_key: str | None = None

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )


from app.utils.logger import get_logger

logger = get_logger(__name__)

try:
    settings = Settings()
    logger.info("System configuration loaded successfully from backend/.env")
except Exception as exc:
    logger.critical("Failed to load system settings from backend/.env: %s", exc)
    raise
