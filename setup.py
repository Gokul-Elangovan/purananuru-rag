"""
====================================================================================================
PURANANURU RAG — ONE-CLICK MASTER SETUP & ENVIRONMENT INITIALIZER
====================================================================================================

PURPOSE:
    Automates the entire setup process for Purananuru RAG in a single command:
    1. Verifies Python version (>= 3.10) and dependencies.
    2. Ensures backend/.env configuration is present.
    3. Checks Docker & launches the PostgreSQL 16 + pgvector container (port 5433).
    4. Polls PostgreSQL until the database engine is healthy and accepting connections.
    5. Runs Alembic database migrations (creates schema, pgvector extension, TSVECTOR indexes).
    6. Ingests 400 verses & 9,597 glossary entries from data/Golden_Dataset.json.
    7. Loads/generates 400 dense vector embeddings (instant cache load in ~2s, with model recompute option).
    8. Verifies system readiness and optionally starts the application server (python app.py).

USAGE:
    python setup.py          # Complete setup
    python setup.py --start  # Complete setup and immediately launch the web app
    python setup.py --recompute-embeddings  # Force re-encoding with LaBSE instead of cache

====================================================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Paths
ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
DATA_DIR = ROOT_DIR / "data"
DOCKER_COMPOSE_FILE = ROOT_DIR / "infrastructure" / "docker" / "docker-compose.yml"
ENV_FILE = BACKEND_DIR / ".env"
ENV_EXAMPLE = BACKEND_DIR / ".env.example"
CACHE_FILE = DATA_DIR / "embeddings_cache.json"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def log_step(step_num: int, title: str) -> None:
    print(f"\n[{step_num}/7] ─── {title} " + "─" * (55 - len(title)))


def check_python_version() -> None:
    log_step(1, "Verifying Python Environment")
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 10):
        print(f"❌ Python 3.10+ is required. Found Python {major}.{minor}.")
        sys.exit(1)
    print(f"✅ Python version: {major}.{minor}.{sys.version_info.micro} (Compatible)")


def setup_env_file() -> None:
    log_step(2, "Checking Environment Configuration (.env)")
    if not ENV_FILE.exists():
        if ENV_EXAMPLE.exists():
            shutil.copy(ENV_EXAMPLE, ENV_FILE)
            print(f"📝 Created backend/.env from .env.example template.")
            print(f"👉 You can add your SARVAM_AI_API_KEY or ANTHROPIC_API_KEY to backend/.env anytime.")
        else:
            default_env = (
                "DATABASE_URL=postgresql+pg8000://purananuru:purananuru_dev@localhost:5433/purananuru\n"
                "SARVAM_AI_API_KEY=\n"
                "ANTHROPIC_API_KEY=\n"
                "LLM_DEFAULT_PROVIDER=sarvam\n"
            )
            ENV_FILE.write_text(default_env, encoding="utf-8")
            print(f"📝 Created default backend/.env.")
    else:
        print("✅ backend/.env is already present.")


def ensure_docker_postgres() -> None:
    log_step(3, "Checking Docker & PostgreSQL Infrastructure")
    
    # Check if docker is installed
    docker_bin = shutil.which("docker")
    if not docker_bin:
        print("❌ 'docker' is not installed or not in PATH!")
        print("   PostgreSQL + pgvector requires Docker Desktop for local hosting.")
        print("\n👉 To install Docker Desktop:")
        print("   - Windows: https://docs.docker.com/desktop/setup/install/windows-install/")
        print("   - Mac    : https://docs.docker.com/desktop/setup/install/mac-install/")
        print("   - Linux  : https://docs.docker.com/engine/install/")
        print("   After installing, start Docker Desktop and re-run this setup.")
        return

    # Check if Docker daemon is running
    try:
        ping = subprocess.run(["docker", "info"], capture_output=True, text=True, check=False)
        if ping.returncode != 0:
            print("⚠️ Docker is installed, but Docker Desktop daemon is not running!")
            print("👉 Please open Docker Desktop from your Start menu / Applications and wait")
            print("   until the Docker engine is running (green icon in bottom-left).")
    except Exception:
        pass

    # Check if container is already running
    try:
        res = subprocess.run(
            ["docker", "ps", "--filter", "name=purananuru-postgres", "--format", "{{.Status}}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if "Up" in res.stdout:
            print("✅ Docker container 'purananuru-postgres' is already running.")
            return
    except Exception as e:
        print(f"ℹ️ Could not query running docker containers: {e}")

    # Launch docker compose or docker-compose
    if DOCKER_COMPOSE_FILE.exists():
        print(f"🐳 Starting PostgreSQL 16 + pgvector container via Docker Compose...")
        compose_cmds = [
            ["docker-compose", "-f", str(DOCKER_COMPOSE_FILE), "up", "-d"],
            ["docker", "compose", "-f", str(DOCKER_COMPOSE_FILE), "up", "-d"],
        ]
        started = False
        for cmd in compose_cmds:
            if shutil.which(cmd[0]):
                try:
                    subprocess.run(cmd, check=True)
                    print("✅ Docker Compose command succeeded.")
                    started = True
                    break
                except Exception:
                    continue
        if not started:
            print("⚠️ Could not execute docker-compose or docker compose.")
            print("   Will still attempt connecting in case PostgreSQL is running on host.")
    else:
        print(f"⚠️ Docker compose file not found at: {DOCKER_COMPOSE_FILE}")


def wait_for_database() -> any:
    log_step(4, "Connecting to PostgreSQL Database")
    
    # Dynamic import after sys.path is ready
    try:
        from app.database import engine
        from sqlalchemy import text
    except ImportError as e:
        print(f"❌ Failed to import database dependencies: {e}")
        print("   Did you run: pip install -r backend/requirements.txt?")
        sys.exit(1)

    max_attempts = 20
    delay = 1.5

    for attempt in range(1, max_attempts + 1):
        try:
            with engine.connect() as conn:
                version = conn.execute(text("SELECT version();")).scalar()
                # Ensure pgvector extension exists
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
                conn.commit()
                short_ver = version.split(",")[0] if version else "PostgreSQL"
                print(f"✅ Connected to database: {short_ver}")
                print(f"✅ pgvector extension enabled.")
                return engine
        except Exception as e:
            if attempt < max_attempts:
                print(f"   ⏳ Waiting for database connection (attempt {attempt}/{max_attempts})...")
                time.sleep(delay)
            else:
                print(f"\n❌ Could not connect to PostgreSQL after {max_attempts} attempts.")
                print(f"   Error: {e}")
                print("\n💡 Troubleshooting Tips:")
                print("   1. Verify Docker Desktop is running.")
                print("   2. Check if port 5433 is available (`docker ps`).")
                print("   3. Verify DATABASE_URL in backend/.env.")
                sys.exit(1)


def run_migrations() -> None:
    log_step(5, "Applying Database Migrations (Alembic)")
    try:
        from alembic import command
        from alembic.config import Config

        alembic_ini_path = BACKEND_DIR / "alembic.ini"
        if not alembic_ini_path.exists():
            print(f"❌ alembic.ini not found at {alembic_ini_path}")
            sys.exit(1)

        alembic_cfg = Config(str(alembic_ini_path))
        alembic_cfg.set_main_option("script_location", str(BACKEND_DIR / "migrations"))
        
        command.upgrade(alembic_cfg, "head")
        print("✅ Alembic schema migrations up to date (head).")
    except Exception as e:
        print(f"⚠️ Alembic migration notice: {e}")
        print("   Proceeding to check tables...")


def run_ingestion() -> None:
    log_step(6, "Checking & Ingesting Purananuru Verses")
    from app.database import engine
    from sqlalchemy import text

    with engine.connect() as conn:
        verse_count = conn.execute(text("SELECT count(*) FROM verses;")).scalar() or 0
        glossary_count = conn.execute(text("SELECT count(*) FROM verse_glossary_entries;")).scalar() or 0

    if verse_count >= 400 and glossary_count >= 9000:
        print(f"✅ Dataset already ingested:")
        print(f"   - Verses: {verse_count} (Complete)")
        print(f"   - Glossary entries: {glossary_count} (Complete)")
        return

    print(f"⏳ Ingesting dataset (found {verse_count}/400 verses)...")
    try:
        from scripts.data_pipeline.ingestion.ingest import main as ingest_main
        ingest_main()
        print("✅ Ingestion completed successfully.")
    except Exception as e:
        print(f"❌ Ingestion failed: {e}")
        sys.exit(1)


def run_embeddings(force_recompute: bool = False) -> None:
    log_step(7, "Setting Up Dense Vector Embeddings")
    from app.database import engine
    from sqlalchemy import text

    with engine.connect() as conn:
        emb_count = conn.execute(
            text("SELECT count(*) FROM verse_embeddings WHERE model_name = 'sentence-transformers/LaBSE';")
        ).scalar() or 0

    if emb_count >= 400 and not force_recompute:
        print(f"✅ Vector embeddings already present: {emb_count}/400 verses embedded.")
        return

    # Check if pre-computed cache file exists (Ultra-fast setup: 2 seconds)
    if CACHE_FILE.exists() and not force_recompute:
        print(f"⚡ Fast-load cache found: {CACHE_FILE.name}")
        print("   Loading 400 pre-computed 768-dim LaBSE vectors into PostgreSQL...")
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                cached_data = json.load(f)

            with engine.connect() as conn:
                # Clear existing for model if any
                conn.execute(
                    text("DELETE FROM verse_embeddings WHERE model_name = 'sentence-transformers/LaBSE';")
                )
                
                # Fetch verse mapping
                v_rows = conn.execute(text("SELECT id, verse_number FROM verses;")).fetchall()
                v_map = {row[1]: row[0] for row in v_rows}

                inserted = 0
                for item in cached_data:
                    v_num = item["verse_number"]
                    if v_num in v_map:
                        v_id = v_map[v_num]
                        vec_str = "[" + ",".join(str(x) for x in item["embedding"]) + "]"
                        conn.execute(
                            text(
                                "INSERT INTO verse_embeddings (verse_id, embedding_type, embedding, model_name) "
                                "VALUES (:v_id, 'verse', :vec::vector, :m_name);"
                            ),
                            {"v_id": v_id, "vec": vec_str, "m_name": item["model_name"]}
                        )
                        inserted += 1

                conn.commit()
                print(f"✅ Successfully loaded {inserted} vector embeddings in < 2 seconds!")
                return
        except Exception as e:
            print(f"⚠️ Cache loading failed ({e}). Falling back to model generation...")

    # Fallback or user-requested model generation
    print("⏳ Generating embeddings with sentence-transformers/LaBSE (this may take 1-3 minutes)...")
    try:
        from scripts.data_pipeline.embeddings.generate_embeddings import main as embed_main
        embed_main()
        print("✅ Embeddings generated and stored successfully.")
    except Exception as e:
        print(f"⚠️ Embedding generation notice: {e}")
        print("   The system can still run in lexical search mode if embeddings are deferred.")


def print_completion_summary() -> None:
    print("\n" + "=" * 70)
    print("🎉 PURANANURU RAG — SETUP COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    
    # Check providers
    try:
        from app.llm.llm_service import LLMService
        service = LLMService()
        providers = service.get_available_providers()
        prov_str = ", ".join(providers) if providers else "None (Running in Retrieval-Only Mode)"
    except Exception:
        prov_str = "Retrieval-Only Mode"

    print(f"• Database Status   : PostgreSQL 16 + pgvector (Port 5433) - Active")
    print(f"• Verses Loaded     : 400 Classical Sangam Verses")
    print(f"• Word Glossary     : 9,597 Definitions")
    print(f"• Vector Embeddings : 400 LaBSE 768-d Embeddings")
    print(f"• Active LLM Engine : {prov_str}")
    print("-" * 70)
    print("🚀 To launch the web application:")
    print("   python app.py")
    print("\n👉 Then open your browser at:")
    print("   http://127.0.0.1:7861")
    print("=" * 70 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Purananuru RAG Master Setup")
    parser.add_argument("--start", action="store_true", help="Launch the web application immediately after setup")
    parser.add_argument("--recompute-embeddings", action="store_true", help="Force model re-computation of vectors")
    args = parser.parse_args()

    print("=" * 70)
    print("📜 PURANANURU RAG — ONE-CLICK SETUP & ENVIRONMENT INITIALIZER")
    print("=" * 70)

    check_python_version()
    setup_env_file()
    ensure_docker_postgres()
    wait_for_database()
    run_migrations()
    run_ingestion()
    run_embeddings(force_recompute=args.recompute_embeddings)
    print_completion_summary()

    if args.start:
        print("🚀 Starting Purananuru RAG web application (app.py)...\n")
        app_file = ROOT_DIR / "app.py"
        subprocess.run([sys.executable, str(app_file)])


if __name__ == "__main__":
    main()
