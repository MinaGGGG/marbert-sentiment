"""Light pre-processing used by the ARBERT & MARBERT paper (Sec. 3.1.2 and 3.4).

The authors only
  1. remove Arabic diacritics (and Tatweel elongation), and
  2. replace URLs, user mentions and hashtags by the generic tokens URL, USER, HASHTAG.
Nothing else is done (no stemming, no letter normalisation, no stop-word removal),
because the models were pre-trained on text processed exactly this way.
"""
import re

# Arabic diacritics (harakat), Quranic annotation marks, superscript alef, and Tatweel (kashida).
_DIACRITICS = re.compile(r"[\u0610-\u061A\u0640\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED]")
_URL = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#\S+")
_SPACES = re.compile(r"\s+")


def clean_text(text) -> str:
    """Apply the paper's pre-processing to one string."""
    text = str(text)
    text = _URL.sub(" URL ", text)          # URLs first, so an '@' inside a URL is not a mention
    text = _MENTION.sub(" USER ", text)
    text = _HASHTAG.sub(" HASHTAG ", text)
    text = _DIACRITICS.sub("", text)
    return _SPACES.sub(" ", text).strip()   # also turns the line breaks inside reviews into spaces
