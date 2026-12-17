"""Rows for the rlvr-taskgen environment. No `verifiers` import, so the export script and tests use it too.

A row is one item of one task in one language:

    {"prompt": [system?, user], "question": str, "answer": str,
     "info": {task, lang, level, seed, size, idx, config, system_prompt_lang}}

`info` is enough to rebuild the item, so scoring regenerates it instead of storing metadata.
Item `idx` uses the same seed in every language: same problem, only the wording changes.
"""
from __future__ import annotations

import json
import random
from functools import lru_cache
from typing import Any, Iterable, Optional

from reasoning_gym.factory import DATASETS, create_dataset
from reasoning_gym.i18n import BANNED, RELEASE_LANGUAGES, TEMPLATES_DIR, load_templates
from reasoning_gym.i18n.levels import file_level
from reasoning_gym.utils import SYSTEM_PROMPTS

__all__ = ["build_rows", "default_tasks", "entry_for", "prompt_for", "score", "select", "system_prompt_for"]

SYSTEM_TASK = "system_prompt"  # templates/system_prompt/<lang>.yaml, key "default"

def default_tasks() -> list[str]:
    """Converted tasks: registered and with an `en.yaml` template."""
    return sorted(t for t in DATASETS if (TEMPLATES_DIR / t / "en.yaml").is_file())


def _languages(languages: Optional[Iterable[str]]) -> list[str]:
    if languages is None or languages == "all":
        return sorted(RELEASE_LANGUAGES - BANNED)
    if isinstance(languages, str):
        languages = [x.strip() for x in languages.split(",") if x.strip()]
    out = []
    for lang in languages:
        if lang in BANNED or lang not in RELEASE_LANGUAGES:
            raise ValueError(f"language '{lang}' is not a release language")
        out.append(lang)
    return out


def select(
    tasks: Optional[Iterable[str]] = None,
    languages: Optional[Iterable[str]] = None,
    min_level: int = 2,
) -> list[tuple[str, str, int]]:
    """(task, lang, level) pairs that have a template file at or above `min_level`. English is always level 4."""
    if tasks is None or tasks == "all":
        tasks = default_tasks()
    elif isinstance(tasks, str):
        tasks = [x.strip() for x in tasks.split(",") if x.strip()]
    out = []
    for task in tasks:
        if task not in DATASETS:
            raise ValueError(f"unknown task '{task}'")
        for lang in _languages(languages):
            lvl = file_level(task, lang)
            if lvl >= max(min_level, 1):
                out.append((task, lang, lvl))
    return out


def system_prompt_for(lang: str, system_prompt: Optional[str] = "auto", min_level: int = 2) -> tuple[Optional[str], Optional[str]]:
    """(text, language of the text) of the system message for a row in `lang`.

    "auto": the `lang` translation if its file is at `min_level` or above, else upstream English.
    "en": upstream English. None: no system message. Any other string: used as is ("custom").
    """
    if system_prompt is None:
        return None, None
    if system_prompt == "en" or (system_prompt == "auto" and lang == "en"):
        return SYSTEM_PROMPTS["default"], "en"
    if system_prompt == "auto":
        if file_level(SYSTEM_TASK, lang) >= max(min_level, 1):
            return load_templates(SYSTEM_TASK, lang)["default"], lang
        return SYSTEM_PROMPTS["default"], "en"
    return system_prompt, "custom"


def prompt_for(question: str, system: Optional[str]) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": system}] if system is not None else []
    return msgs + [{"role": "user", "content": question}]


@lru_cache(maxsize=512)
def _dataset(task: str, lang: str, seed: int, size: int, config: str):
    return create_dataset(task, language=lang, seed=seed, size=size, **json.loads(config))


def entry_for(info: dict) -> dict[str, Any]:
    ds = _dataset(info["task"], info["lang"], int(info["seed"]), int(info["size"]), info.get("config") or "{}")
    return ds[int(info["idx"])]


def score(answer: Optional[str], info: dict) -> float:
    """Score an extracted answer with the task's own `score_answer`, on the regenerated item."""
    ds = _dataset(info["task"], info["lang"], int(info["seed"]), int(info["size"]), info.get("config") or "{}")
    try:
        return float(ds.score_answer(answer, ds[int(info["idx"])]))
    except Exception:
        return 0.0


def build_rows(
    tasks: Optional[Iterable[str]] = None,
    languages: Optional[Iterable[str]] = None,
    n: int = 100,
    seed: int = 42,
    min_level: int = 2,
    task_configs: Optional[dict[str, dict]] = None,
    shuffle: bool = True,
    system_prompt: Optional[str] = "auto",
) -> list[dict[str, Any]]:
    """`n` items per (task, language). Item `idx` is the same problem in every language.

    `system_prompt`: see `system_prompt_for`; the system message goes in each row's `prompt`.
    """
    task_configs = task_configs or {}
    rows = []
    for task, lang, lvl in select(tasks, languages, min_level):
        system, system_lang = system_prompt_for(lang, system_prompt, min_level)
        config = json.dumps(task_configs.get(task, {}), sort_keys=True)
        ds = _dataset(task, lang, seed, n, config)
        for idx in range(n):
            entry = ds[idx]
            gold = entry.get("answer")
            rows.append(
                {
                    "prompt": prompt_for(entry["question"], system),
                    "question": entry["question"],
                    "answer": "" if gold is None else str(gold),
                    "info": {
                        "task": task,
                        "lang": lang,
                        "level": lvl,
                        "seed": seed,
                        "size": n,
                        "idx": idx,
                        "config": config,
                        "system_prompt_lang": system_lang,
                    },
                }
            )
    if shuffle:
        random.Random(seed).shuffle(rows)
    return rows
