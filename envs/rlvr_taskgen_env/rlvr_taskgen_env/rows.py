"""Rows for the rlvr-taskgen environment. No `verifiers` import, so the export script and tests use it too.

A row is one item of one task in one language:

    {"prompt": [system?, user], "question": str, "answer": str,
     "info": {task, lang, level, seed, size, idx, config, licence,
              answer_instruction, instruction_lang, system_prompt_lang[, wording_lang]}}

`info` is enough to rebuild the item, so scoring regenerates it instead of storing metadata.
Item `idx` uses the same seed in every language: same problem, only the wording changes.

A language alias (`reasoning_gym.i18n.ALIASES`, e.g. `no` -> `nb`) gives the rows of its target
code. Such rows keep the requested code in `info.lang` and add `info.wording_lang` (the code whose
templates were used); rows of other codes have no `wording_lang`, so their content is unchanged.

The answer-format instruction (`<answer>...</answer>`) is Reasoning Gym's "default" system prompt,
in the row's language from `templates/system_prompt/<lang>.yaml` (English when that file is below
`min_level`). `answer_instruction` puts it at the end of the user message ("user", default), in the
system message ("system") or nowhere ("none").
"""
from __future__ import annotations

import copy
import json
import os
import random
import re
from functools import lru_cache
from typing import Any, Iterable, Optional

from reasoning_gym.factory import DATASETS, create_dataset
from reasoning_gym.i18n import ALIASES, BANNED, RELEASE_LANGUAGES, TEMPLATES_DIR, load_templates, resolve_language
from reasoning_gym.i18n.levels import file_level
from reasoning_gym.licences import ALLOWED_LICENCES, is_allowlisted, licence_of, sources_of
from reasoning_gym.utils import SYSTEM_PROMPTS

__all__ = [
    "ANSWER_INSTRUCTIONS",
    "BENCHMARK_EVAL_TASKS",
    "HASH_SEED_TASKS",
    "LICENCE_SCOPES",
    "NON_DETERMINISTIC_TASKS",
    "answer_instruction_for",
    "build_rows",
    "check_tasks",
    "normalise_number",
    "default_tasks",
    "entry_for",
    "prompt_for",
    "prompt_parts",
    "resolve_prompt_args",
    "score",
    "score_entry",
    "select",
    "system_prompt_for",
    "wording_lang",
]

SYSTEM_TASK = "system_prompt"  # templates/system_prompt/<lang>.yaml, key "default"
ANSWER_INSTRUCTIONS = ("user", "system", "none")
LICENCE_SCOPES = ("allowlisted", "all")
# Same seed, different output across runs (upstream): cannot be exported or scored by regeneration.
NON_DETERMINISTIC_TASKS = frozenset({"codeio"})
# Same seed, different output across processes unless PYTHONHASHSEED is fixed: upstream builds a sympy
# set of monomials and picks from its iteration order, which depends on the string hash seed. Four other
# tasks had this problem (isomorphic_strings, knight_swap, ransom_note, word_ladder) and now pin the
# hashes of their strings (reasoning_gym/pinned_hash.py); they match upstream under PYTHONHASHSEED=0.
HASH_SEED_TASKS = frozenset({"polynomial_multiplication"})
# By default these load the evaluation split of a public benchmark, so training on them would
# contaminate it. Usable on request; `arc_agi` with task_configs {"arc_agi": {"use_eval": False}}
# keeps to the public training tasks.
BENCHMARK_EVAL_TASKS = frozenset({"arc_agi"})


def python_hash_seed() -> Optional[str]:
    """The fixed PYTHONHASHSEED of this process, or None when string hashing is randomised.

    Read from the environment, which Python only honours at start-up: setting it from inside a
    running process does not count, so it must be set by the launcher."""
    value = os.environ.get("PYTHONHASHSEED")
    return None if value in (None, "", "random") else value


def _check_scope(licence_scope: str) -> None:
    if licence_scope not in LICENCE_SCOPES:
        raise ValueError(f"licence_scope must be one of {LICENCE_SCOPES}, got {licence_scope!r}")


def default_tasks(licence_scope: str = "allowlisted") -> list[str]:
    """Converted tasks (registered, with an `en.yaml` template) that are deterministic across processes
    (not in `NON_DETERMINISTIC_TASKS` or `HASH_SEED_TASKS`), do not load a benchmark's evaluation split
    (`BENCHMARK_EVAL_TASKS`) and, for `licence_scope="allowlisted"`,
    whose every source licence is in `ALLOWED_LICENCES`."""
    _check_scope(licence_scope)
    return sorted(
        t
        for t in DATASETS
        if (TEMPLATES_DIR / t / "en.yaml").is_file()
        and t not in NON_DETERMINISTIC_TASKS
        and t not in HASH_SEED_TASKS
        and t not in BENCHMARK_EVAL_TASKS
        and (licence_scope == "all" or is_allowlisted(t))
    )


def check_tasks(tasks: Iterable[str], licence_scope: str = "allowlisted") -> None:
    """Raise ValueError for a task that is unknown, non-deterministic, hash-seed dependent while this
    process has no fixed PYTHONHASHSEED, or outside `licence_scope`."""
    _check_scope(licence_scope)
    for task in tasks:
        if task not in DATASETS:
            raise ValueError(f"unknown task '{task}'")
        if task in NON_DETERMINISTIC_TASKS:
            raise ValueError(
                f"task '{task}' is not deterministic (same seed, different output), so its rows cannot be "
                "exported or scored by regeneration"
            )
        if task in HASH_SEED_TASKS and python_hash_seed() is None:
            raise ValueError(
                f"task '{task}' gives a different item for the same seed in each Python process unless "
                "PYTHONHASHSEED is fixed; set the same PYTHONHASHSEED (e.g. 0) in every process that builds "
                "or scores rows"
            )
        if licence_scope == "allowlisted" and not is_allowlisted(task):
            bad = ", ".join(f"{name}: {lic}" for name, lic in sources_of(task) if lic not in ALLOWED_LICENCES)
            raise ValueError(
                f"task '{task}' has sources outside the licence allow-list ({bad}); "
                "pass licence_scope='all' to use it anyway"
            )


def wording_lang(info: dict) -> str:
    """The code whose templates a row uses: `info["wording_lang"]` if set, else `info["lang"]`
    resolved through `ALIASES`."""
    return info.get("wording_lang") or resolve_language(info["lang"])


def _languages(languages: Optional[Iterable[str]]) -> list[str]:
    """Requested codes, in order. "all" = the release languages (never an alias).

    An alias (`ALIASES`) is accepted; asking for an alias and its target together raises,
    because both would give the same items."""
    if languages is None or languages == "all":
        return sorted(RELEASE_LANGUAGES - BANNED)
    if isinstance(languages, str):
        languages = [x.strip() for x in languages.split(",") if x.strip()]
    out = []
    for lang in languages:
        target = resolve_language(lang)
        if target in BANNED or target not in RELEASE_LANGUAGES:
            raise ValueError(f"language '{lang}' is not a release language")
        out.append(lang)
    for alias, target in ALIASES.items():
        if alias in out and target in out:
            raise ValueError(
                f"languages '{alias}' and '{target}' give the same items ('{alias}' is an alias of '{target}'); "
                "ask for one of them"
            )
    return out


def _tasks(tasks: Optional[Iterable[str]], licence_scope: str) -> list[str]:
    if tasks is None or tasks == "all":
        return default_tasks(licence_scope)
    if isinstance(tasks, str):
        tasks = [x.strip() for x in tasks.split(",") if x.strip()]
    tasks = list(tasks)
    check_tasks(tasks, licence_scope)
    return tasks


def select(
    tasks: Optional[Iterable[str]] = None,
    languages: Optional[Iterable[str]] = None,
    min_level: int = 2,
    licence_scope: str = "allowlisted",
) -> list[tuple[str, str, int]]:
    """(task, lang, level) pairs that have a template file at or above `min_level`. English is always level 4."""
    out = []
    langs = _languages(languages)
    for task in _tasks(tasks, licence_scope):
        for lang in langs:
            lvl = file_level(task, resolve_language(lang))
            if lvl >= max(min_level, 1):
                out.append((task, lang, lvl))
    return out


def answer_instruction_for(lang: str, min_level: int = 2, english: bool = False) -> tuple[str, str]:
    """(text, language of the text) of the answer-format instruction for a row in `lang`.

    The `lang` translation of Reasoning Gym's "default" system prompt if its file is at `min_level`
    or above, else upstream English. `english=True` always gives English. An alias (`no`) uses its
    target's file, and the returned language is the target (`nb`).
    """
    lang = resolve_language(lang)
    if english or lang == "en":
        return SYSTEM_PROMPTS["default"], "en"
    if file_level(SYSTEM_TASK, lang) >= max(min_level, 1):
        return load_templates(SYSTEM_TASK, lang)["default"], lang
    return SYSTEM_PROMPTS["default"], "en"


def system_prompt_for(
    lang: str, system_prompt: Optional[str] = "auto", min_level: int = 2
) -> tuple[Optional[str], Optional[str]]:
    """Legacy: (text, language of the text) of the system message for a row in `lang`.

    "auto": the answer instruction in `lang` (see `answer_instruction_for`). "en": upstream English.
    None, "" or "none": no system message. Any other string: used as is ("custom").
    """
    if not system_prompt or system_prompt == "none":
        return None, None
    if system_prompt in ("auto", "en"):
        return answer_instruction_for(lang, min_level, english=system_prompt == "en")
    return system_prompt, "custom"


def resolve_prompt_args(
    system_prompt: Optional[str], answer_instruction: Optional[str]
) -> tuple[Optional[str], str, bool]:
    """Map (system_prompt, answer_instruction) to (custom system text or None, instruction mode, English only).

    `system_prompt` None or "" = no system message; any other string = that text, verbatim.
    `answer_instruction` "user" (default), "system" or "none".
    Legacy keywords of `system_prompt` keep their old meaning:
      - "auto": instruction as the system message, in the row language (= answer_instruction "system");
      - "en":   the same, always in English;
      - "none": no system message and no instruction (= answer_instruction "none").
    Combinations: "auto"/"en" with answer_instruction "user" or "none" raise (contradiction);
    "none" with an explicit answer_instruction uses that mode; a custom system text with
    answer_instruction "system" raises (it would need two system messages).
    """
    if answer_instruction is not None and answer_instruction not in ANSWER_INSTRUCTIONS:
        raise ValueError(f"answer_instruction must be one of {ANSWER_INSTRUCTIONS}, got {answer_instruction!r}")
    if system_prompt is not None and not isinstance(system_prompt, str):
        raise ValueError(f"system_prompt must be a string or None, got {type(system_prompt).__name__}")
    if system_prompt in ("auto", "en"):
        if answer_instruction not in (None, "system"):
            raise ValueError(
                f"system_prompt={system_prompt!r} (legacy) puts the answer instruction in the system message; "
                f"it cannot be combined with answer_instruction={answer_instruction!r}. "
                "Use system_prompt=None with answer_instruction instead."
            )
        return None, "system", system_prompt == "en"
    if system_prompt == "none":
        return None, answer_instruction or "none", False
    if not system_prompt:
        return None, answer_instruction or "user", False
    if answer_instruction == "system":
        raise ValueError("a custom system_prompt cannot be combined with answer_instruction='system'")
    return system_prompt, answer_instruction or "user", False


def prompt_for(question: str, system: Optional[str]) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": system}] if system is not None else []
    return msgs + [{"role": "user", "content": question}]


def prompt_parts(
    question: str,
    lang: str,
    system_prompt: Optional[str] = None,
    answer_instruction: Optional[str] = None,
    min_level: int = 2,
) -> tuple[list[dict[str, str]], dict[str, Optional[str]]]:
    """(prompt messages, info fields) for one row. Arguments: see `resolve_prompt_args`.

    "user" mode: the user message is the question, a blank line, then the instruction text.
    """
    custom, mode, english = resolve_prompt_args(system_prompt, answer_instruction)
    text, text_lang = (None, None) if mode == "none" else answer_instruction_for(lang, min_level, english)
    return _assemble(question, custom, mode, text, text_lang)


def _assemble(question, custom, mode, text, text_lang):
    system, system_lang = (custom, "custom") if custom is not None else (None, None)
    user = question
    if mode == "system":
        system, system_lang = text, text_lang
    elif mode == "user":
        user = f"{question}\n\n{text.strip()}"
    fields = {"answer_instruction": mode, "instruction_lang": text_lang, "system_prompt_lang": system_lang}
    return prompt_for(user, system), fields


# One dataset object per (task, lang, seed, size, config): the default set alone is 84 tasks x 36
# languages = 3024 groups, so the cache must be larger than that or a mixed run evicts constantly.
@lru_cache(maxsize=4096)
def _dataset(task: str, lang: str, seed: int, size: int, config: str):
    return create_dataset(task, language=lang, seed=seed, size=size, **json.loads(config))


def _key(info: dict) -> tuple[str, str, int, int, str]:
    return info["task"], wording_lang(info), int(info["seed"]), int(info["size"]), info.get("config") or "{}"


# Regenerated items, so that the many rollouts of one example regenerate it once (some tasks,
# e.g. futoshiki, take about a second per item).
@lru_cache(maxsize=8192)
def _entry(task: str, lang: str, seed: int, size: int, config: str, idx: int) -> dict[str, Any]:
    return _dataset(task, lang, seed, size, config)[idx]


def entry_for(info: dict) -> dict[str, Any]:
    """The regenerated item for a row's `info` (cached). Returns a copy: callers may change it.

    No scorer was seen to change its entry (all-scope tasks, en, 3 items, gold and 3 wrong
    answers), but the copy keeps a future one from corrupting the cache.
    """
    return copy.deepcopy(_entry(*_key(info), int(info["idx"])))


# Number answers. Gold numbers are ASCII (`-`, digits, `.`; no digit grouping) in every language:
# checked over all tasks and all languages with a template, 5 items each, --seed 42. A model writing in a language may still use a typographic minus or group digits with
# a no-break or thin space. Only those characters are normalised; comma vs point is left alone.
_PLAIN_NUMBER = re.compile(r"-?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?")
_MINUS = "−‒–﹣－"  # minus sign, figure dash, en dash, small and fullwidth hyphen-minus
_GROUP = "   "  # no-break space, narrow no-break space, thin space
_SPACED_NUMBER = re.compile(
    rf"[-{_MINUS}]?\d{{1,3}}([{_GROUP}]\d{{3}})+([.,]\d+)?|[{_MINUS}](\d+([.,]\d*)?|[.,]\d+)([eE][-+{_MINUS}]?\d+)?"
)


def normalise_number(answer: Optional[str], gold: Any) -> Optional[str]:
    """The answer with a typographic minus made ASCII `-` and no-break/thin-space digit grouping
    (groups of three) removed, or None when that does not apply: the gold answer is not a plain
    ASCII number, the whole answer (stripped) is not one number in that form, or nothing changes."""
    if not isinstance(answer, str) or not isinstance(gold, str) or not _PLAIN_NUMBER.fullmatch(gold.strip()):
        return None
    text = answer.strip()
    if not _SPACED_NUMBER.fullmatch(text):
        return None
    out = text.translate({ord(c): "-" for c in _MINUS}).translate({ord(c): None for c in _GROUP})
    return out if out != answer else None


def score_entry(answer: Optional[str], info: dict, entry: dict[str, Any]) -> float:
    """Score an extracted answer against an item from `entry_for(info)` with the task's own
    `score_answer`.

    When that score is below 1, the gold answer is a plain number and the answer is a number with
    a typographic minus or no-break/thin-space digit grouping (`normalise_number`), the scorer runs
    once more on the normalised answer and the higher score is returned. So the value (reported as
    `raw_score`) is the task scorer's own value, on the answer as written or on its normalised form.
    A wrong number stays wrong: only the sign and grouping characters change. Exceptions from the
    first call propagate unless the normalised answer scores without raising.
    """
    ds = _dataset(*_key(info))
    alt = normalise_number(answer, entry.get("answer"))
    try:
        raw = float(ds.score_answer(answer, entry))
    except Exception:
        if alt is None:
            raise
        try:
            return float(ds.score_answer(alt, entry))
        except Exception:
            pass
        raise
    if raw < 1.0 and alt is not None:
        try:
            raw = max(raw, float(ds.score_answer(alt, entry)))
        except Exception:
            pass
    return raw


def score(answer: Optional[str], info: dict) -> float:
    """Score an extracted answer with the task's own `score_answer`, on the regenerated item.

    Exceptions (from regeneration or from the scorer) propagate; the caller reports them.
    """
    return score_entry(answer, info, entry_for(info))


def build_rows(
    tasks: Optional[Iterable[str]] = None,
    languages: Optional[Iterable[str]] = None,
    n: int = 100,
    seed: int = 42,
    min_level: int = 2,
    task_configs: Optional[dict[str, dict]] = None,
    shuffle: bool = True,
    system_prompt: Optional[str] = None,
    answer_instruction: Optional[str] = None,
    licence_scope: str = "allowlisted",
) -> list[dict[str, Any]]:
    """`n` items per (task, language). Item `idx` is the same problem in every language.

    `system_prompt`, `answer_instruction`: see `resolve_prompt_args`. `licence_scope`: "allowlisted"
    (default) keeps only tasks whose sources all have a licence in `ALLOWED_LICENCES`; "all" allows any.
    """
    custom, mode, english = resolve_prompt_args(system_prompt, answer_instruction)  # fail before generating
    task_configs = task_configs or {}
    rows = []
    for task, lang, lvl in select(tasks, languages, min_level, licence_scope):
        config = json.dumps(task_configs.get(task, {}), sort_keys=True)
        source = resolve_language(lang)
        alias = {"wording_lang": source} if source != lang else {}
        ds = _dataset(task, source, seed, n, config)
        licence = licence_of(task)
        text, text_lang = (None, None) if mode == "none" else answer_instruction_for(lang, min_level, english)
        for idx in range(n):
            entry = ds[idx]
            gold = entry.get("answer")
            prompt, fields = _assemble(entry["question"], custom, mode, text, text_lang)
            rows.append(
                {
                    "prompt": prompt,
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
                        "licence": licence,
                        **fields,
                        **alias,
                    },
                }
            )
    if shuffle:
        random.Random(seed).shuffle(rows)
    return rows
