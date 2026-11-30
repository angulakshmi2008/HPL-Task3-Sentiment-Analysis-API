"""Text cleaning and normalization utilities shared by training and API inference."""

from __future__ import annotations

import html
import re

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_NON_ALPHA_RE = re.compile(r"[^a-z0-9'\s]+")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize review text while preserving negations and apostrophes.

    Steps:
    1. Unescape HTML entities and strip HTML tags (e.g., '<br />').
    2. Lowercase and remove URLs.
    3. Keep alphanumeric characters, apostrophes (e.g., "don't"), and whitespace.
    4. Collapse repeated whitespace.
    """
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    cleaned = html.unescape(text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = cleaned.lower()
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned
