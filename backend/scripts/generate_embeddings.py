import sys
from pathlib import Path

# Allow the script to import the backend `app` package.
BACKEND_DIR = Path(__file__).resolve().parents[1]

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
