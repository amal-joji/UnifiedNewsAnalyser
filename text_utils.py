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
