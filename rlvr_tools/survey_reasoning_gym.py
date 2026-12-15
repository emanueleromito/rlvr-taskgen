#!/usr/bin/env python3
"""Static survey of a reasoning-gym checkout: tasks, English text per task, data files used.

Parses source with `ast` only; never imports or runs the surveyed code.
Usage: python -I tools/survey_reasoning_gym.py <path/to/reasoning-gym> --out <survey.tsv>
Prints a summary and the SHA-256 of the TSV.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import re
from pathlib import Path

WORD = re.compile(r"[A-Za-z]{3,}")


def english_strings(tree: ast.AST) -> list[str]:
    """String constants that look like natural-language text (>= 3 words), minus docstrings."""
    doc_ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                doc_ids.add(id(body[0].value))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            if len(WORD.findall(node.value)) >= 3:
                out.append(node.value)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    pkg = args.root / "reasoning_gym"
    rows = []
    for py in sorted(pkg.glob("*/*.py")):
        if py.name == "__init__.py" or py.parent.name in ("coaching", "data"):
            continue
        src = py.read_text(encoding="utf-8")
        tree = ast.parse(src)
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "register_dataset" and node.args:
                a = node.args[0]
                names.append(a.value if isinstance(a, ast.Constant) else getattr(a, "id", "?"))
        if not names:
            continue
        strs = english_strings(tree)
        words = sum(len(WORD.findall(s)) for s in strs)
        uses_data = bool(re.search(r"read_data_file|get_data_file_path|from \.\.data|reasoning_gym\.data", src))
        has_score = "def score_answer" in src
        has_curr = "Curriculum" in src
        rows.append((py.parent.name, py.stem, ",".join(map(str, names)), len(strs), words,
                     int(uses_data), int(has_score), int(has_curr)))
    header = "domain\tmodule\tregistered\tn_text_strings\tn_text_words\tuses_data_files\tcustom_scorer\thas_curriculum"
    body = "\n".join("\t".join(map(str, r)) for r in rows)
    text = header + "\n" + body + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")

    print(f"task modules: {len(rows)}")
    by_dom: dict[str, list] = {}
    for r in rows:
        by_dom.setdefault(r[0], []).append(r)
    print("domain            tasks  text_words(median)  use_data  custom_scorer  curriculum")
    for d, rs in sorted(by_dom.items()):
        w = sorted(x[4] for x in rs)
        print(f"{d:16s} {len(rs):6d} {w[len(w)//2]:12d} {sum(x[5] for x in rs):13d} "
              f"{sum(x[6] for x in rs):10d} {sum(x[7] for x in rs):12d}")
    w = sorted(r[4] for r in rows)
    print(f"text words per task: min={w[0]} median={w[len(w)//2]} max={w[-1]} total={sum(w)}")
    print(f"tasks using data files: {sum(r[5] for r in rows)}; with custom scorer: {sum(r[6] for r in rows)}; "
          f"with curriculum: {sum(r[7] for r in rows)}")
    print(f"sha256({args.out.name})={hashlib.sha256(text.encode('utf-8')).hexdigest()}")


if __name__ == "__main__":
    main()
