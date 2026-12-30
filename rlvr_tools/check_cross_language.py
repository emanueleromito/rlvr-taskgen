#!/usr/bin/env python3
"""Contracts 2 and 3 for converted tasks (config has a `language` field).

For each converted task and each language that has a template file:
  - same seed and index => metadata equal to English, ignoring the key "language"   (contract 2, T1)
    and the text (not the presence) of keys listed in WORDING_META for that task;
    for WORD_TASKS (T6: the words are the problem) only the shape of the metadata is compared
    (same keys at every depth, same value types), since the words come from each language's list
  - the gold answer scores 1.0 with the task's own scorer, in every language        (contract 3, T4/T5)
  - the question differs from the English one                                       (T9)

Usage: <python> rlvr_tools/check_cross_language.py [--tasks NAME,..] [--n 50] [--seed 42] [--config JSON]
       [--langs CODE,..]
--config applies to every task checked; use it with --tasks.
--langs restricts the check to the given language codes (comma-separated); the English
baseline is still generated as the reference. Default: every language with a template file.
With --langs the report also gives per-language coverage and lists requested task/language
combinations that have no template file (MISSING lines, informational). An empty --langs
selector is an error, and any filtered run (--tasks and/or --langs) that checks 0 items
fails instead of passing vacuously. Without filters the report is unchanged.
Prints a report and its SHA-256. Exit 1 on any error.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "reasoning_gym" / "i18n" / "templates"
IGNORE_META = {"language"}
# Metadata keys (at any depth) that upstream fills with prompt wording, so they are translated.
# They must still be present in both; only their text is not compared.
WORDING_META = {
    "manipulate_matrix": {"instruction"},
    "string_manipulation": {"selected_rules"},
    "syllogism": {"premise1", "premise2", "conclusion"},
    "knights_knaves": {"knight_knave_terms"},
    "needle_haystack": {"question"},
}
# T6 tasks: non-English items draw words from reasoning_gym/data/words/<lang>.txt.
WORD_TASKS = {
    "sentence_reordering",
    "emoji_mystery",
    "caesar_cipher",
    "spell_backward",
    "letter_counting",
    "word_sequence_reversal",
    "word_sorting",
    "letter_jumble",
    "group_anagrams",
    "word_ladder",
}


def _shape(v):
    if isinstance(v, dict):
        return {k: _shape(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [type(v).__name__] + sorted({json.dumps(_shape(x), sort_keys=True) for x in v})
    return type(v).__name__


def _strip(v, keys):
    if isinstance(v, dict):
        return {k: ("<wording>" if k in keys else _strip(x, keys)) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_strip(x, keys) for x in v]
    return v


def norm(meta, task: str = "") -> str:
    meta = {k: v for k, v in (meta or {}).items() if k not in IGNORE_META}
    meta = _strip(meta, WORDING_META.get(task, set()))
    if task in WORD_TASKS:
        meta = _shape(meta)
    return json.dumps(meta, sort_keys=True, ensure_ascii=False, default=repr)


def select_languages(available: list[str], wanted: set[str] | None) -> list[str]:
    """The per-task template languages to check. `wanted=None` keeps all (default, unchanged
    behaviour); otherwise only the requested codes, in the original order. The English
    baseline is generated separately and is not part of this list."""
    if wanted is None:
        return available
    return [lang for lang in available if lang in wanted]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default="{}", help='JSON of extra config fields, e.g. \'{"format_style":"natural"}\'')
    ap.add_argument("--langs", default=None, help="comma-separated language codes to check (default: all)")
    a = ap.parse_args()
    extra = json.loads(a.config)

    import reasoning_gym
    from reasoning_gym.factory import DATASETS
    from reasoning_gym.i18n.languages import RELEASE_LANGUAGES

    wanted = None
    if a.langs is not None:
        wanted = {code.strip() for code in a.langs.split(",") if code.strip()}
        if not wanted:
            ap.error("--langs: empty language selector (give comma-separated codes, or omit --langs)")
        unknown = sorted(wanted - set(RELEASE_LANGUAGES))
        if unknown:
            ap.error(f"--langs: unknown language code(s) {unknown}; allowed: {sorted(RELEASE_LANGUAGES)}")

    converted = sorted(t for t, (_, cfg) in DATASETS.items() if "language" in {f.name for f in dataclasses.fields(cfg)})
    if a.tasks:
        converted = [t for t in converted if t in a.tasks.split(",")]
    errs: list[str] = []
    checked = no_gold = 0
    checked_by_lang: dict[str, int] = {}
    tasks_by_lang: dict[str, int] = {}
    missing: list[str] = []
    for t in converted:
        langs = sorted(p.stem for p in (TEMPLATES / t).glob("*.yaml")) if (TEMPLATES / t).exists() else []
        if wanted is not None:
            # requested task/language combinations without a template file: reported, not failures
            missing += [f"{t}/{lang}" for lang in sorted(wanted) if lang not in langs]
        if "en" not in langs:
            errs.append(f"{t}: converted but no en.yaml")
            continue
        langs = select_languages(langs, wanted)
        base = reasoning_gym.create_dataset(t, seed=a.seed, size=a.n, language="en", **extra)
        en_items = [base[i] for i in range(a.n)]
        for lang in langs:
            ds = (
                base if lang == "en" else reasoning_gym.create_dataset(t, seed=a.seed, size=a.n, language=lang, **extra)
            )
            bad_meta = bad_score = same_q = 0
            for i in range(a.n):
                it = en_items[i] if lang == "en" else ds[i]
                if lang != "en":
                    if norm(it.get("metadata"), t) != norm(en_items[i].get("metadata"), t):
                        bad_meta += 1
                        if bad_meta == 1:
                            errs.append(f"{t}/{lang} idx={i}: metadata differs from English (T1)")
                    if it["question"] == en_items[i]["question"]:
                        same_q += 1
                # answer None: upstream stores no gold (rubiks_cube, rush_hour, propositional_logic
                # score by simulating the move list); nothing to score, counted as no_gold
                s = None if it["answer"] is None else ds.score_answer(it["answer"], it)
                if s is None:
                    no_gold += 1
                elif s != 1.0:
                    bad_score += 1
                    if bad_score == 1:
                        errs.append(f"{t}/{lang} idx={i}: gold answer {it['answer']!r} scores {s} (T4/T5)")
                checked += 1
                checked_by_lang[lang] = checked_by_lang.get(lang, 0) + 1
            tasks_by_lang[lang] = tasks_by_lang.get(lang, 0) + 1
            if bad_meta > 1 or bad_score > 1:
                errs.append(f"{t}/{lang}: {bad_meta} metadata mismatches, {bad_score} gold-score failures of {a.n}")
            if same_q:
                errs.append(f"{t}/{lang}: {same_q} of {a.n} questions identical to English (T9)")
    # a filtered run that checked nothing must not pass vacuously (empty selector, typo,
    # or no template in any requested language); the unfiltered default is unchanged
    if (bool(a.tasks) or wanted is not None) and checked == 0:
        errs.append(f"filtered run checked 0 items; check the selectors (tasks={a.tasks!r}, langs={a.langs!r})")
    lines = [f"converted_tasks={len(converted)} items_checked={checked} no_gold={no_gold} errors={len(errs)}"]
    if wanted is not None:
        lines.append(f"filter_langs={','.join(sorted(wanted))}")
        for lang in sorted(wanted):
            lines.append(f"coverage {lang}: tasks={tasks_by_lang.get(lang, 0)} items={checked_by_lang.get(lang, 0)}")
        lines += [f"MISSING {m}: no template file" for m in missing]
    lines += [f"ERROR {e}" for e in errs]
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    print(f"sha256={hashlib.sha256(text.encode('utf-8')).hexdigest()}")
    print("PASS" if not errs else "FAIL")
    return 0 if not errs else 1


if __name__ == "__main__":
    raise SystemExit(main())
