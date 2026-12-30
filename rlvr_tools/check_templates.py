#!/usr/bin/env python3
"""Check template files: reasoning_gym/i18n/templates/<task>/<lang>.yaml against en.yaml.

Errors (exit 1):
  - language code not in the allowed list (T: hub target languages; never ru, ka)
  - missing en.yaml for a task that has other languages
  - keys differ from English (recursive)                                  T1/T2
  - a list has a different length than in English                         T1
  - a string has a different set of {placeholders} than in English        T2
    (with a plural block {n, plural, one {..} other {..}}: checked per branch,
    keys must be the language's CLDR categories and include the required ones)
  - markup tags (<answer>, </answer>, ...) differ from English: the scorer needs them
  - a plural block in an English file (English must stay identical upstream)
  - empty string (except MAY_BE_EMPTY keys, e.g. mahjong_puzzle articles)
  - _meta missing, or drafted_by missing, or drafted_by names a banned
    drafter (llama, claude, anthropic)                                    T11
  - _meta.history (optional) malformed, or disagrees with reviewed_by
Warnings (no failure):
  - string identical to English (possibly untranslated)                   T9
  - list items that differ only by case/punctuation/spacing
  - reviewed_by is null (unreviewed)

Usage: <python> rlvr_tools/check_templates.py [--root reasoning_gym/i18n/templates] [--task NAME]
Prints a report and its SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import string
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BANNED_DRAFTERS = ("llama", "claude", "anthropic")  # T11

sys.path.insert(0, str(ROOT))
from reasoning_gym.i18n.languages import BANNED
from reasoning_gym.i18n.languages import RELEASE_LANGUAGES as ALLOWED  # noqa: E402  single source
from reasoning_gym.i18n.plural import CATEGORIES, REQUIRED, find_blocks  # noqa: E402

TAG = re.compile(r"</?[A-Za-z_]+>")


def placeholders(s: str) -> set[str]:
    """Fields with their conversion and format spec: '{n:1|r}' must not pass as '{n}' (T2)."""
    out = set()
    for _, field, spec, conv in string.Formatter().parse(s):
        if field is not None:
            out.add(field + (f"!{conv}" if conv else "") + (f":{spec}" if spec else ""))
    return out


def plural_variants(s: str, lang: str | None, errs: list[str], path: str) -> list[str]:
    """The string with each plural block replaced by each of its branches (`#` -> `{var}`).

    Without blocks: [s]. Branch keys are checked against `lang`'s CLDR categories.
    Blocks are varied together by branch index, enough to see every branch once.
    """
    blocks = find_blocks(s)
    if not blocks:
        return [s]
    for _, _, var, br in blocks:
        if lang is not None:
            allowed, need = set(CATEGORIES.get(lang, ())), set(REQUIRED.get(lang, ()))
            if extra := sorted(set(br) - allowed):
                errs.append(f"{path}: plural '{var}' has {extra}, not {lang} categories {sorted(allowed)}")
            if missing := sorted(need - set(br)):
                errs.append(f"{path}: plural '{var}' misses {lang} categories {missing}")
    width = max(len(br) for *_, br in blocks)
    out = []
    for k in range(width):
        parts, last = [], 0
        for start, end, var, br in blocks:
            body = list(br.values())[min(k, len(br) - 1)]
            parts += [s[last:start], body.replace("#", "{" + var + "}"), "{" + var + "}" if "#" not in body else ""]
            last = end
        out.append("".join(parts) + s[last:])
    return out


def normalise(s: str) -> str:
    """Text with case, punctuation and spacing removed; placeholders kept."""
    return "".join(c for c in s.casefold() if c.isalnum() or c in "{}_")


def near_duplicates(items: list) -> dict[int, int]:
    """{index: earlier index} for list items that differ only by case/punctuation/spacing."""
    seen: dict[str, int] = {}
    out: dict[int, int] = {}
    for i, v in enumerate(items):
        if not isinstance(v, str):
            continue
        k = normalise(v)
        if k in seen:
            out[i] = seen[k]
        else:
            seen[k] = i
    return out


# keys a language may leave empty: English articles ("a"/"an") that have no equivalent
# in article-less languages (mahjong_puzzle); the sentence then leaves the slot out
MAY_BE_EMPTY = {"article_a", "article_an"}

HISTORY_EVENTS = {"draft", "repair", "model_check", "human_review", "clause_removed"}


def check_history(meta: dict, where: str, errs: list[str]) -> None:
    """_meta.history is optional; if present it must be a list of known events and agree with reviewed_by."""
    hist = meta.get("history")
    if hist is None:
        return
    if not isinstance(hist, list) or not all(isinstance(h, dict) for h in hist):
        errs.append(f"{where}: _meta.history must be a list of mappings")
        return
    for i, h in enumerate(hist):
        if h.get("event") not in HISTORY_EVENTS:
            errs.append(f"{where}: _meta.history[{i}] unknown event {h.get('event')!r}")
    rev = meta.get("reviewed_by")
    reviews = [h for h in hist if h.get("event") == "human_review"]
    if rev and str(rev).startswith("human:") and not any(h.get("by") == rev for h in reviews):
        errs.append(f"{where}: reviewed_by {rev} but no human_review event by them in _meta.history")
    if reviews and not rev:
        errs.append(f"{where}: _meta.history has a human_review but reviewed_by is null")


def compare(en, other, path: str, errs: list[str], warns: list[str], lang: str | None = None) -> None:
    """Structure check of `other` against English. `lang` enables the plural category check."""
    if isinstance(en, dict):
        if not isinstance(other, dict):
            errs.append(f"{path}: expected a mapping")
            return
        for k in sorted(set(en) ^ set(other), key=str):
            errs.append(f"{path}/{k}: key {'missing' if k in en else 'not in English'}")
        for k in sorted(set(en) & set(other), key=str):
            compare(en[k], other[k], f"{path}/{k}", errs, warns, lang)
    elif isinstance(en, list):
        if not isinstance(other, list):
            errs.append(f"{path}: expected a list")
            return
        if len(en) != len(other):
            errs.append(f"{path}: list length {len(other)} != English {len(en)} (T1: changes RNG draws)")
        for i, j in near_duplicates(other).items():
            if i not in near_duplicates(en):
                warns.append(f"{path}[{i}]: near-duplicate of [{j}] (alternatives should differ)")
        for i, (e, o) in enumerate(zip(en, other)):
            compare(e, o, f"{path}[{i}]", errs, warns, lang)
    elif isinstance(en, str):
        if not isinstance(other, str):
            errs.append(f"{path}: expected a string")
            return
        if not other.strip() and path.rsplit("/", 1)[-1] not in MAY_BE_EMPTY:
            errs.append(f"{path}: empty string")
        try:
            pe = placeholders(en)
            variants = plural_variants(other, lang, errs, path)
            pos = [placeholders(v) for v in variants]
        except ValueError as e:
            errs.append(f"{path}: bad format string: {e}")
            return
        if sorted(TAG.findall(en)) != sorted(TAG.findall(other)):
            errs.append(
                f"{path}: tags {sorted(TAG.findall(other))} != English {sorted(TAG.findall(en))} "
                "(keep them unchanged)"
            )
        for po in {frozenset(p) for p in pos}:
            if pe != po:
                errs.append(f"{path}: placeholders {sorted(po)} != English {sorted(pe)} (T2)")
        # letters outside {placeholders}: "{number}. {rule}" has no words, so identical is fine
        if other == en and sum(c.isalpha() for c in re.sub(r"\{[^{}]*\}", "", en)) >= 8:
            warns.append(f"{path}: identical to English (T9?)")


def plural_paths(v, path: str = "") -> list[str]:
    if isinstance(v, dict):
        return [p for k, x in v.items() if k != "_meta" for p in plural_paths(x, f"{path}/{k}")]
    if isinstance(v, list):
        return [p for i, x in enumerate(v) for p in plural_paths(x, f"{path}[{i}]")]
    try:
        return [path] if isinstance(v, str) and find_blocks(v) else []
    except ValueError:
        return [path]


def check_task(task_dir: Path, errs: list[str], warns: list[str]) -> int:
    files = sorted(task_dir.glob("*.yaml"))
    en_file = task_dir / "en.yaml"
    if not en_file.exists():
        errs.append(f"{task_dir.name}: no en.yaml")
        return len(files)
    en = yaml.safe_load(en_file.read_text(encoding="utf-8")) or {}
    for f in files:
        lang = f.stem
        where = f"{task_dir.name}/{f.name}"
        if lang in BANNED or lang not in ALLOWED:
            errs.append(f"{where}: language '{lang}' not allowed")
        data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        meta = data.get("_meta")
        if not isinstance(meta, dict) or not meta.get("drafted_by"):
            errs.append(f"{where}: _meta.drafted_by missing (T11)")
        else:
            drafter = str(meta.get("drafted_by")).lower()
            for banned in BANNED_DRAFTERS:
                if banned in drafter:
                    errs.append(f"{where}: drafted by '{banned}' (T11, never allowed)")
            if lang != "en" and not meta.get("reviewed_by"):
                warns.append(f"{where}: unreviewed")
            check_history(meta, where, errs)
        if lang == "en":
            for p in plural_paths(data):
                errs.append(f"{where}{p}: plural block in English (English must equal upstream)")
            continue
        compare(
            {k: v for k, v in en.items() if k != "_meta"},
            {k: v for k, v in data.items() if k != "_meta"},
            where,
            errs,
            warns,
            lang,
        )
    return len(files)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "reasoning_gym" / "i18n" / "templates"))
    ap.add_argument("--task", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    dirs = [root / a.task] if a.task else (sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else [])
    errs: list[str] = []
    warns: list[str] = []
    nfiles = sum(check_task(d, errs, warns) for d in dirs)
    lines = [f"tasks={len(dirs)} files={nfiles} errors={len(errs)} warnings={len(warns)}"]
    lines += [f"ERROR {e}" for e in errs] + [f"WARN  {w}" for w in warns]
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    print(f"sha256={hashlib.sha256(text.encode('utf-8')).hexdigest()}")
    print("PASS" if not errs else "FAIL")
    return 0 if not errs else 1


if __name__ == "__main__":
    raise SystemExit(main())
