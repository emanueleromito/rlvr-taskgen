"""Per-task, per-language wording for Reasoning Gym tasks.

Templates live in `templates/<task>/<lang>.yaml`. Each file has a `_meta` section
(drafted_by, reviewed_by, notes) and the task's wording keys. See I18N.md at the repo root.

    tpl = load_templates("basic_arithmetic", "it")
    tpl["question_templates"]  # same length and order as in en.yaml
"""

from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml

from .languages import ALIASES, BANNED, DEFAULT_LANGUAGE, RELEASE_LANGUAGES, resolve_language
from .plural import wrap as _wrap_plurals

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

__all__ = [
    "ALIASES",
    "BANNED",
    "DEFAULT_LANGUAGE",
    "RELEASE_LANGUAGES",
    "TEMPLATES_DIR",
    "available_languages",
    "load_templates",
    "resolve_language",
    "validate_language",
]


def _root(root: Optional[Path]) -> Path:
    return Path(root) if root is not None else TEMPLATES_DIR


def available_languages(task: str, root: Optional[Path] = None) -> list[str]:
    """Sorted language codes that have a template file for `task` (banned and unknown codes excluded)."""
    d = _root(root) / task
    if not d.is_dir():
        return []
    return sorted(p.stem for p in d.glob("*.yaml") if p.stem in RELEASE_LANGUAGES and p.stem not in BANNED)


def validate_language(task: str, language: str, root: Optional[Path] = None) -> None:
    """Raise ValueError unless `language` is allowed and has a template file for `task`.

    Meant for config `validate()` methods.
    """
    if not isinstance(language, str):
        raise ValueError(f"language must be a string, got {type(language).__name__}")
    if language in BANNED:
        raise ValueError(f"language '{language}' is not allowed in this project")
    if language not in RELEASE_LANGUAGES:
        raise ValueError(f"language '{language}' is not a release language code")
    if not (_root(root) / task / f"{language}.yaml").is_file():
        have = ", ".join(available_languages(task, root)) or "none"
        raise ValueError(f"task '{task}' has no '{language}' templates (available: {have})")


@lru_cache(maxsize=None)
def _read(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return data


def load_templates(task: str, language: str = DEFAULT_LANGUAGE, root: Optional[Path] = None) -> dict[str, Any]:
    """Return the wording for `task` in `language`, without `_meta`.

    The result is a fresh copy: callers may mutate it without affecting later calls.
    In non-English files, strings with plural blocks (`{n, plural, one {...} other {...}}`)
    come back as `plural.PluralStr`, whose `.format()` picks the branch; English is never
    wrapped, so its output cannot change.
    """
    validate_language(task, language, root)
    data = _read(str(_root(root) / task / f"{language}.yaml"))
    out = {k: copy.deepcopy(v) for k, v in data.items() if k != "_meta"}
    if language == DEFAULT_LANGUAGE:
        return out
    return _wrap_plurals(out, language)
