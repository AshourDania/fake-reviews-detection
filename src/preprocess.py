"""Text preprocessing used across training and the API.

Mirrors the pipeline from the original senior project:
  1. lowercase
  2. remove punctuation and special characters
  3. stemming (Porter) and POS-aware lemmatization (WordNet)
Stopwords and rare words are intentionally KEPT (the project found that
removing them hurt detection: function-word patterns are a strong signal
for machine-generated text).
"""
from __future__ import annotations

import re
import string
from functools import lru_cache

import nltk
from nltk.stem import PorterStemmer, WordNetLemmatizer

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_stemmer = PorterStemmer()
_lemmatizer = WordNetLemmatizer()


_NLTK_READY = False


def ensure_nltk() -> None:
    """Download the NLTK data used for lemmatization if it is missing (first run only)."""
    global _NLTK_READY
    if _NLTK_READY:
        return
    for pkg, path in [
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
        ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)
    _NLTK_READY = True


def lowercase(text: str) -> str:
    return str(text).lower()


def remove_punctuation(text: str) -> str:
    return text.translate(_PUNCT_TABLE)


def remove_special_chars(text: str) -> str:
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean(text: str) -> str:
    """Steps 1-2: lowercase, strip punctuation and special characters."""
    return remove_special_chars(remove_punctuation(lowercase(text)))


@lru_cache(maxsize=200_000)
def _stem(word: str) -> str:
    return _stemmer.stem(word)


def stem(text: str) -> str:
    return " ".join(_stem(w) for w in text.split())


# WordNet POS tags as plain strings, so importing this module needs no NLTK data
_POS_MAP = {"J": "a", "V": "v", "N": "n", "R": "r"}


def lemmatize(text: str) -> str:
    tokens = text.split()
    if not tokens:
        return ""
    ensure_nltk()
    tagged = nltk.pos_tag(tokens)
    return " ".join(
        _lemmatizer.lemmatize(w, _POS_MAP.get(tag[0], "n")) for w, tag in tagged
    )


def preprocess(text: str) -> str:
    """Full pipeline used by the models: clean -> lemmatize."""
    return lemmatize(clean(text))
