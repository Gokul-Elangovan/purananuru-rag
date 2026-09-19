import re
import unicodedata


ZERO_WIDTH_CHARS = {
    "\u200b",  # ZERO WIDTH SPACE
    "\u200c",  # ZERO WIDTH NON-JOINER (ZWNJ)
    "\u200d",  # ZERO WIDTH JOINER (ZWJ)
    "\ufeff",  # ZERO WIDTH NO-BREAK SPACE (BOM)
    "\u00ad",  # SOFT HYPHEN
    "\u200e",  # LEFT-TO-RIGHT MARK
    "\u200f",  # RIGHT-TO-LEFT MARK
}


def normalize_text(text: str | None) -> str | None:
    if text is None:
        return None

    if not isinstance(text, str):
        return text

    for char in ZERO_WIDTH_CHARS:
        text = text.replace(char, "")

    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_list(items: list[str] | None) -> list[str]:
    if not items:
        return []
    return [
        normalized
        for item in items
        if (normalized := normalize_text(item))
    ]
