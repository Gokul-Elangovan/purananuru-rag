from app.models import Verse


def build_verse_embedding_text(verse: Verse) -> str:
    themes = ", ".join(verse.themes or [])
    key_phrases = ", ".join(verse.key_phrases or [])

    return "\n".join(
        [
            f"Title: {verse.title}",
            f"Original Tamil: {verse.text_original}",
            f"Tamil Explanation: {verse.explanation_tamil}",
            f"English Explanation: {verse.explanation_english}",
            f"Themes: {themes}",
            f"Key Phrases: {key_phrases}",
        ]
    )
