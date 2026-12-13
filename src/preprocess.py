"""Light tweet preprocessing matching Abdul-Mageed et al. (2021), Section 3.1.2."""

import re

# Arabic diacritics: vowel marks, shadda, sukun, superscript alef, and Quranic marks.
DIACRITICS_RE = re.compile(r"[\u0617-\u061A\u064B-\u065F\u0670]")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")


def clean_tweet(text: str) -> str:
    """Remove Arabic diacritics and replace URLs, mentions, and hashtags with paper tokens."""
    cleaned = DIACRITICS_RE.sub("", str(text))
    cleaned = URL_RE.sub("URL", cleaned)
    cleaned = MENTION_RE.sub("USER", cleaned)
    cleaned = HASHTAG_RE.sub("HASHTAG", cleaned)
    return cleaned


def count_preprocessing_changes(texts) -> dict:
    """Count how many rows match each paper rule and how many rows change overall."""
    counts = {
        "diacritics": 0,
        "urls": 0,
        "mentions": 0,
        "hashtags": 0,
        "total_changed_rows": 0,
    }
    for raw in texts:
        text = str(raw)
        if DIACRITICS_RE.search(text):
            counts["diacritics"] += 1
        if URL_RE.search(text):
            counts["urls"] += 1
        if MENTION_RE.search(text):
            counts["mentions"] += 1
        if HASHTAG_RE.search(text):
            counts["hashtags"] += 1
        if clean_tweet(text) != text:
            counts["total_changed_rows"] += 1
    return counts
