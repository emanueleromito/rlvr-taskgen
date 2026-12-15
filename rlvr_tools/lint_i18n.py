#!/usr/bin/env python3
"""Static lint for converted task modules (files under reasoning_gym/ that import the i18n loader).

Errors (exit 1):
  L1 (T9)  user-facing prose left in Python: a string literal or f-string with >= 3 words,
           outside docstrings, raise/assert/logging/warnings/print calls and description=/help= args
  L2 (T2)  sentence built by concatenation: `+` or `%` between a prose string and a variable
Warnings:
  L3 (T1)  rng.choice/choices/sample/shuffle on something whose source mentions
           template/word/name: make sure its length is the same in every language

Usage: <python> rlvr_tools/lint_i18n.py [FILE ...]   (default: all converted modules)
Prints a report and its SHA-256.
"""
from __future__ import annotations

import ast
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "reasoning_gym"
WORD = re.compile(r"[^\W\d_]{2,}")
QUIET_CALLS = {"print", "warn", "debug", "info", "warning", "error", "exception", "critical"}
QUIET_KWARGS = {"description", "help"}
RNG_METHODS ={"choice", "choices", "sample", "shuffle"}
RISKY = re.compile(r"templ|word|name|noun|phrase", re.I)


def is_converted(src: str) -> bool:
    return "reasoning_gym.i18n" in src or "from ..i18n" in src or "from ...i18n" in src or "from .i18n" in src


def prose_words(node) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return len(WORD.findall(node.value))
    if isinstance(node, ast.JoinedStr):
        return sum(len(WORD.findall(v.value)) for v in node.values
                   if isinstance(v, ast.Constant) and isinstance(v.value, str))
    return 0


def lint(path: Path, src: str) -> tuple[list[str], list[str]]:
    tree = ast.parse(src)
    errs, warns = [], []
    skip: set[int] = set()
    for node in ast.walk(tree):
        # docstrings
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                skip.add(id(first.value))
        # messages that are not shown to the model
        if isinstance(node, (ast.Raise, ast.Assert)):
            for sub in ast.walk(node):
                skip.add(id(sub))
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name in QUIET_CALLS:
                for sub in ast.walk(node):
                    skip.add(id(sub))
            for kw in node.keywords:  # developer-facing labels, e.g. curriculum description=
                if kw.arg in QUIET_KWARGS:
                    for sub in ast.walk(kw.value):
                        skip.add(id(sub))
            if isinstance(fn, ast.Attribute) and name in RNG_METHODS and node.args:
                arg_src = ast.get_source_segment(src, node.args[0]) or ""
                if RISKY.search(arg_src):
                    warns.append(f"{path.name}:{node.lineno} L3 rng.{name}({arg_src[:60]}): length must not depend on language (T1)")
        if isinstance(node, ast.Subscript):  # dict keys / indices like d["some key here"]
            for sub in ast.walk(node.slice):
                skip.add(id(sub))
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
            sides = [node.left, node.right]
            if any(prose_words(s) >= 1 and id(s) not in skip for s in sides) and \
               any(not isinstance(s, (ast.Constant, ast.JoinedStr, ast.BinOp)) for s in sides):
                errs.append(f"{path.name}:{node.lineno} L2 sentence built by concatenation (T2)")
                for s in sides:
                    skip.add(id(s))
    for node in ast.walk(tree):
        if id(node) in skip:
            continue
        if isinstance(node, ast.JoinedStr):
            for v in node.values:
                skip.add(id(v))
        if prose_words(node) >= 3:
            text = node.value if isinstance(node, ast.Constant) else (ast.get_source_segment(src, node) or "")
            errs.append(f"{path.name}:{node.lineno} L1 prose in code: {text[:70]!r} (T9)")
    return errs, warns


def main() -> int:
    args = [Path(p) for p in sys.argv[1:]]
    files = args or sorted(p for p in PKG.rglob("*.py") if "i18n" not in p.parts)
    errs, warns, n = [], [], 0
    for f in files:
        src = f.read_text(encoding="utf-8")
        if not is_converted(src):
            continue
        n += 1
        e, w = lint(f, src)
        errs += e
        warns += w
    lines = [f"converted_modules={n} errors={len(errs)} warnings={len(warns)}"]
    lines += [f"ERROR {e}" for e in errs] + [f"WARN  {w}" for w in warns]
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    print(f"sha256={hashlib.sha256(text.encode('utf-8')).hexdigest()}")
    print("PASS" if not errs else "FAIL")
    return 0 if not errs else 1


if __name__ == "__main__":
    raise SystemExit(main())
