import re
import string
from typing import Iterable, Optional, Set


def get_stopwords() -> Set[str]:
    """Loads English stopwords via NLTK, downloading if needed."""
    import nltk
    from nltk.corpus import stopwords

    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


def clean_text(text: str, stop_words: Optional[Iterable[str]] = None) -> str:
    """Normalizes headline text by removing URLs, punctuation, digit tokens, and stopwords."""
    active_stops = set(stop_words) if stop_words is not None else set()
    cleaned = str(text).lower()
    cleaned = re.sub(r"https?://\S+|www\.\S+", "", cleaned)
    cleaned = re.sub(r"[%s]" % re.escape(string.punctuation), "", cleaned)
    cleaned = re.sub(r"\w*\d\w*", "", cleaned)
    words = [w for w in cleaned.split() if w not in active_stops]
    return " ".join(words)


def extract_headline_stats(text: str, stop_words: Optional[Iterable[str]] = None) -> dict:
    """Returns basic length and token statistics for a news headline."""
    raw = str(text)
    cleaned = clean_text(raw, stop_words=stop_words)
    return {
        "char_count": len(raw.strip()),
        "raw_word_count": len(raw.split()),
        "cleaned_token_count": len(cleaned.split()) if cleaned else 0,
    }
