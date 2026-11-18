"""
====================================================================================================
PURANANURU RAG - BATCH VECTOR EMBEDDING GENERATOR
====================================================================================================

PURPOSE:
    Generates 1024-dimensional dense vector embeddings for ingested Purananuru verses and stores
    them into the verse_embeddings pgvector table.

EXECUTION ROLE:
    [Setup & Ingestion Batch Script] - Run during initial setup or dataset re-embedding.

TECHNIQUES & ALGORITHMS:
    - BAAI/bge-m3 / LaBSE Multilingual Embeddings: Dense text vector encoding.
    - PostgreSQL pgvector extension: Vector storage and index management.
    - Batch Processing: Processes verses in configurable batches (default 32) with incremental commits.

HOW IT WORKS:
    1. Queries existing verses in PostgreSQL database.
    2. Identifies verses missing vector embeddings for target model.
    3. Builds unified embedding context strings using build_verse_embedding_text().
    4. Encodes batch text using EmbeddingService.encode().
    5. Stores vector embeddings into VerseEmbedding table.

LOGGING & ERROR TRACING:
    Logs batch progress and exception rollbacks to app.log.
====================================================================================================
"""

import sys
from pathlib import Path

_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))



from sqlalchemy import select

from app.database import SessionLocal
from app.models import Verse, VerseEmbedding
from app.rag.embedding import EmbeddingService, MODEL_NAME
from app.rag.text_builder import build_verse_embedding_text


EMBEDDING_TYPE = "verse"
BATCH_SIZE = 32


def main() -> None:
    session = SessionLocal()

    try:
        # ---------------------------------------------------------
        # 1. Load verses
        # ---------------------------------------------------------
        verses = session.scalars(
            select(Verse).order_by(Verse.verse_number)
        ).all()

        print(f"Found {len(verses)} verses.")

        if not verses:
            raise RuntimeError(
                "No verses found in PostgreSQL."
            )

        # ---------------------------------------------------------
        # 2. Find embeddings that already exist
        # ---------------------------------------------------------
        existing_ids = set(
            session.scalars(
                select(VerseEmbedding.verse_id).where(
                    VerseEmbedding.embedding_type == EMBEDDING_TYPE,
                    VerseEmbedding.model_name == MODEL_NAME,
                )
            ).all()
        )

        print(
            f"Existing embeddings: {len(existing_ids)}"
        )

        # ---------------------------------------------------------
        # 3. Select only verses that need embeddings
        # ---------------------------------------------------------
        verses_to_embed = [
            verse
            for verse in verses
            if verse.id not in existing_ids
        ]

        print(
            f"Verses requiring embeddings: "
            f"{len(verses_to_embed)}"
        )

        if not verses_to_embed:
            print(
                "All verses already have embeddings."
            )
            return

        # ---------------------------------------------------------
        # 4. Load embedding model
        # ---------------------------------------------------------
        print(
            f"Loading embedding model: {MODEL_NAME}"
        )

        embedding_service = EmbeddingService()

        # ---------------------------------------------------------
        # 5. Process verses in batches
        # ---------------------------------------------------------
        for start in range(
            0,
            len(verses_to_embed),
            BATCH_SIZE,
        ):
            batch = verses_to_embed[
                start:start + BATCH_SIZE
            ]

            print(
                f"\nProcessing batch "
                f"{start + 1}-"
                f"{min(start + BATCH_SIZE, len(verses_to_embed))}"
                f" of {len(verses_to_embed)}"
            )

            # Build the text that will be embedded.
            texts = [
                build_verse_embedding_text(verse)
                for verse in batch
            ]

            # Generate embeddings.
            embeddings = embedding_service.encode(
                texts
            )

            # -----------------------------------------------------
            # 6. Store embeddings in PostgreSQL
            # -----------------------------------------------------
            for verse, embedding in zip(
                batch,
                embeddings,
            ):
                session.add(
                    VerseEmbedding(
                        verse_id=verse.id,
                        embedding_type=EMBEDDING_TYPE,
                        embedding=embedding,
                        model_name=MODEL_NAME,
                    )
                )

            # Commit each batch.
            session.commit()

            processed = min(
                start + BATCH_SIZE,
                len(verses_to_embed),
            )

            print(
                f"Stored embeddings: "
                f"{processed}/{len(verses_to_embed)}"
            )

        print(
            "\nEmbedding generation completed successfully."
        )

    except Exception:
        session.rollback()
        raise

    finally:
        session.close()


if __name__ == "__main__":
    main()
