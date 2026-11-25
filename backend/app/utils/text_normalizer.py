import re
import unicodedata
from dataclasses import dataclass


ZERO_WIDTH_CHARS = {
    "\u200b",  # ZERO WIDTH SPACE
    "\u200c",  # ZERO WIDTH NON-JOINER (ZWNJ)
    "\u200d",  # ZERO WIDTH JOINER (ZWJ)
    "\ufeff",  # ZERO WIDTH NO-BREAK SPACE (BOM)
    "\u00ad",  # SOFT HYPHEN
    "\u200e",  # LEFT-TO-RIGHT MARK
    "\u200f",  # RIGHT-TO-LEFT MARK
}


@dataclass(frozen=True)
class NormalizedQuery:
    raw_query: str
    normalized_query: str
    cleaned_query: str
    has_elongations: bool = False


def collapse_repeated_characters(text: str) -> tuple[str, bool]:
    """
    Carefully collapses informal character elongations common in casual chat & Thanglish
    (e.g., 'sooollluuu' -> 'sollu', 'brooo' -> 'bro', 'rombaaa' -> 'romba').
    Preserves valid doubled consonants in Thanglish/Tamil (like 'll', 'tt', 'nn', 'pp').
    Leaves Tamil Unicode characters completely intact.
    """
    original = text
    # 1. 3+ identical Latin vowels -> collapse to 1 (or 2 if word-initial/semantic, e.g., 'aaa' -> 'a', 'ooo' -> 'o')
    text = re.sub(r"([aeiouAEIOU])\1{2,}", r"\1", text)

    # 2. 3+ identical Latin consonants -> collapse to 2 (e.g., 'llll' -> 'll', 'tttt' -> 'tt')
    text = re.sub(r"([^aeiouAEIOU\s\u0B80-\u0BFF0-9_])\1{2,}", r"\1\1", text)

    # 3. Trailing elongated vowels in colloquial Thanglish (e.g. 'sollaa' -> 'solla', 'broo' -> 'bro')
    # only when 3+ were present (already handled by step 1)
    has_elongations = text != original
    return text, has_elongations


def normalize_punctuation(text: str) -> str:
    """Normalizes noisy repeated punctuation while preserving semantic question marks and exclamation."""
    # Collapse repeated exclamation/question marks (e.g. '????' -> '?', '!!' -> '!')
    text = re.sub(r"([!?.,;:])\1+", r"\1", text)
    # Remove space before punctuation marks
    text = re.sub(r"\s+([!?.,;:])", r"\1", text)
    return text


def normalize_text(text: str | None, collapse_elongations: bool = True) -> str | None:
    """
    Full deterministic normalization:
    - Strips zero-width characters and invisible formatting.
    - Applies Unicode NFC normalization.
    - Collapses excessive character elongations (if collapse_elongations=True).
    - Normalizes noisy punctuation and excessive whitespace.
    - Preserves Tamil script, casing, and raw lexical structure.
    """
    if text is None:
        return None

    if not isinstance(text, str):
        return text

    for char in ZERO_WIDTH_CHARS:
        text = text.replace(char, "")

    text = unicodedata.normalize("NFC", text)

    if collapse_elongations:
        text, _ = collapse_repeated_characters(text)

    text = normalize_punctuation(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_query_object(raw_query: str) -> NormalizedQuery:
    """
    Returns an immutable NormalizedQuery holding both raw and normalized representations
    for non-destructive downstream retrieval and debugging.
    """
    raw = raw_query or ""
    norm = normalize_text(raw, collapse_elongations=True) or ""
    # Cleaned: lowercase for case-insensitive matching
    cleaned = norm.lower()
    has_elong = norm != raw.strip()
    return NormalizedQuery(
        raw_query=raw,
        normalized_query=norm,
        cleaned_query=cleaned,
        has_elongations=has_elong,
    )


def normalize_list(items: list[str] | None) -> list[str]:
    if not items:
        return []
    return [
        normalized
        for item in items
        if (normalized := normalize_text(item))
    ]
