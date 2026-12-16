"""Per-language word lists for the word tasks (W6, trap T6).

Lists live in `reasoning_gym/data/words/<lang>.txt` (CC BY-SA 4.0, see SOURCES.md there):
lower case, NFC, letters of the language only, most frequent first. English never uses
them: English keeps the upstream data files, so English output stays identical.

    words = load_words("it")          # tuple of str, frequency order
    has_words("ga")                   # False: no source for ga, mt, nn
"""
from __future__ import annotations

import unicodedata
from functools import lru_cache

from ..data import get_data_file_path

__all__ = ["has_words", "load_words", "nfc"]


def has_words(language: str) -> bool:
    return get_data_file_path(f"words/{language}.txt").is_file()


@lru_cache(maxsize=None)
def load_words(language: str) -> tuple[str, ...]:
    """All words of the language's list, in frequency order. ValueError if there is no list."""
    if not has_words(language):
        raise ValueError(f"no word list for language '{language}' (see reasoning_gym/data/words/SOURCES.md)")
    text = get_data_file_path(f"words/{language}.txt").read_text(encoding="utf-8")
    return tuple(w for w in text.splitlines() if w)


def nfc(s: str) -> str:
    """NFC form, for comparing answers in non-English languages (T8)."""
    return unicodedata.normalize("NFC", s)
