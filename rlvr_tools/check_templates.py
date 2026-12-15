#!/usr/bin/env python3
"""Check template files: reasoning_gym/i18n/templates/<task>/<lang>.yaml against en.yaml.

Errors (exit 1):
  - language code not in the allowed list (T: hub target languages; never ru, ka)
  - missing en.yaml for a task that has other languages
  - keys differ from English (recursive)                                  T1/T2
  - a list has a different length than in English                         T1
  - a string has a different set of {placeholders} than in English        T2
  - empty string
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
import string
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BANNED_DRAFTERS = ("llama", "claude", "anthropic")  # T11

sys.path.insert(0, str(ROOT))
from reasoning_gym.i18n.languages import BANNED, RELEASE_LANGUAGES as ALLOWED  # noqa: E402  single source


def placeholders(s: str) -> set[str]:
    out = set()
    for _, field, _, _ in string.Formatter().parse(s):
        if field is not None:
            out.add(field)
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


HISTORY_EVENTS = {"draft", "repair", "model_check", "human_review"}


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


def compare(en, other, path: str, errs: list[str], warns: list[str]) -> None:
    if isinstance(en, dict):
        if not isinstance(other, dict):
            errs.append(f"{path}: expected a mapping")
            return
        for k in sorted(set(en) ^ set(other), key=str):
            errs.append(f"{path}/{k}: key {'missing' if k in en else 'not in English'}")
        for k in sorted(set(en) & set(other), key=str):
            compare(en[k], other[k], f"{path}/{k}", errs, warns)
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
            compare(e, o, f"{path}[{i}]", errs, warns)
    elif isinstance(en, str):
        if not isinstance(other, str):
            errs.append(f"{path}: expected a string")
            return
        if not other.strip():
            errs.append(f"{path}: empty string")
        try:
            pe, po = placeholders(en), placeholders(other)
        except ValueError as e:
            errs.append(f"{path}: bad format string: {e}")
            return
        if pe != po:
            errs.append(f"{path}: placeholders {sorted(po)} != English {sorted(pe)} (T2)")
        if other == en and sum(c.isalpha() for c in en) >= 8:
            warns.append(f"{path}: identical to English (T9?)")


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
            continue
        compare({k: v for k, v in en.items() if k != "_meta"},
                {k: v for k, v in data.items() if k != "_meta"}, where, errs, warns)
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
