"""
====================================================================================================
PURANANURU RAG - VERSE TEXT BUILDER
====================================================================================================

PURPOSE:
    Constructs unified text representations combining Tamil verse stanzas, English translation,
    poet name, thinai, thurai, themes, and key phrases for dense embedding generation.

EXECUTION ROLE:
    [Production Core Pipeline] - Text representation builder for vector indexing.

TECHNIQUES & ALGORITHMS:
    - Structured Metadata Concatenation: Formats structured verse attributes into clean string context.

HOW IT WORKS:
    1. Extracts themes and key phrases arrays from Verse ORM instance.
    2. Formats labeled fields for Title, Original Tamil, Explanations, Themes, and Key Phrases.
    3. Returns consolidated string chunk used by EmbeddingService during ingestion.
====================================================================================================
"""

from app.models import Verse



def build_verse_embedding_text(verse) -> str:
    if isinstance(verse, dict):
        title = verse.get("title", "")
        text_original = verse.get("text_original", "")
        explanation_tamil = verse.get("explanation_tamil", "")
        explanation_english = verse.get("explanation_english", "")
        themes = ", ".join(verse.get("themes") or [])
        key_phrases = ", ".join(verse.get("key_phrases") or [])
    else:
        title = verse.title
        text_original = verse.text_original
        explanation_tamil = verse.explanation_tamil
        explanation_english = verse.explanation_english
        themes = ", ".join(verse.themes or [])
        key_phrases = ", ".join(verse.key_phrases or [])

    return "\n".join(
        [
            f"Title: {title}",
            f"Original Tamil: {text_original}",
            f"Tamil Explanation: {explanation_tamil}",
            f"English Explanation: {explanation_english}",
            f"Themes: {themes}",
            f"Key Phrases: {key_phrases}",
        ]
    )
