"""Per-language sentences for sentence_reordering (W6, trap T6).

Files `reasoning_gym/data/sentences/<lang>.tsv` (Tatoeba, CC BY 2.0 FR, see SOURCES.md there):
one sentence per line as `id<TAB>username<TAB>text`, NFC, in id order. English never uses them:
English keeps the upstream text, so English output stays identical.

    load_sentences("it")      # tuple of str (text only)
    has_sentences("en")       # False
"""
from __future__ import annotations

from functools import lru_cache

from ..data import get_data_file_path

__all__ = ["has_sentences", "load_sentences"]


def has_sentences(language: str) -> bool:
    return get_data_file_path(f"sentences/{language}.tsv").is_file()


@lru_cache(maxsize=None)
def load_sentences(language: str) -> tuple[str, ...]:
    """Sentence texts of the language, in file order. ValueError if there is no file."""
    if not has_sentences(language):
        raise ValueError(f"no sentence file for language '{language}' (see reasoning_gym/data/sentences/SOURCES.md)")
    text = get_data_file_path(f"sentences/{language}.tsv").read_text(encoding="utf-8")
    return tuple(line.split("\t", 2)[2] for line in text.splitlines() if line)
