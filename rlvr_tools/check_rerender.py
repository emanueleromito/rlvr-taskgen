#!/usr/bin/env python3
"""Can each reasoning-gym task's question be rebuilt from its metadata?

For every registered task, generate K items (default config) and compare questions:
  - "variable" tokens = word/number tokens not shared by all K questions of that task
  - a variable token is "covered" if it appears in the item's metadata or answer,
    ignoring metadata strings that are ready-made prose (>= 4 words and contained in the question);
    matching is case-insensitive
Classes:
  A  every variable token is covered                 -> can be re-worded from metadata
  B  only words are uncovered (no numbers)           -> several templates or word content; needs a look
  C  numbers are uncovered                           -> metadata is missing values
  X  could not be generated here (error or timeout)

This is a heuristic triage, not a proof. Each task runs in its own process with a timeout.
Usage: <venv python> tools/check_rerender.py --out _local/out/rerender.tsv --seed 42 [--k 12]
Prints a summary and the SHA-256 of the TSV.
"""
from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import re
from pathlib import Path

TOK = re.compile(r"[^\W\d_]+|\d+")
WORD3 = re.compile(r"[^\W\d_]{3,}")
SKIP_KEYS = {"difficulty", "source_dataset", "source_index"}


def flatten(obj, question: str, out: list[str], prose: list[str], key: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in SKIP_KEYS:
                continue
            out.append(str(k)) if not isinstance(k, str) else None
            flatten(v, question, out, prose, str(k))
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            flatten(v, question, out, prose, key)
    elif isinstance(obj, str):
        if len(WORD3.findall(obj)) >= 4 and obj.strip() and obj.strip() in question:
            prose.append(key)
        else:
            out.append(obj)
    elif obj is not None:
        out.append(str(obj))


def analyse(name: str, k: int, seed: int, q) -> None:
    try:
        import reasoning_gym

        ds = reasoning_gym.create_dataset(name, size=k, seed=seed)
        items = [ds[i] for i in range(k)]
        category = ds.category
        toks = [set(TOK.findall(it["question"].lower())) for it in items]
        common = set.intersection(*toks)
        unc_num: set[str] = set()
        unc_alpha: set[str] = set()
        prose_fields: set[str] = set()
        bad_items = 0
        for it, t in zip(items, toks):
            flat: list[str] = []
            prose: list[str] = []
            flatten(it.get("metadata", {}), it["question"], flat, prose)
            prose_fields.update(prose)
            avail = set(TOK.findall((" ".join(flat) + " " + str(it.get("answer", ""))).lower()))
            unc = (t - common) - avail
            n = {x for x in unc if x.isdigit()}
            a = unc - n
            unc_num |= n
            unc_alpha |= a
            bad_items += bool(unc)
        cls = "C" if unc_num else ("B" if unc_alpha else "A")
        qlen = sum(len(it["question"]) for it in items) // k
        q.put((name, category, cls, k, bad_items, len(unc_num), len(unc_alpha),
               ",".join(sorted(prose_fields)), " ".join(sorted(unc_alpha)[:8]), qlen, ""))
    except Exception as e:  # noqa: BLE001
        q.put((name, "?", "X", k, 0, 0, 0, "", "", 0, f"{type(e).__name__}: {str(e)[:80]}"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args()

    from reasoning_gym.factory import DATASETS

    names = sorted(n for n in DATASETS if n != "composite")
    rows = []
    for name in names:
        q: mp.Queue = mp.Queue()
        p = mp.Process(target=analyse, args=(name, args.k, args.seed, q))
        p.start()
        try:
            rows.append(q.get(timeout=args.timeout))
        except Exception:  # noqa: BLE001
            rows.append((name, "?", "X", args.k, 0, 0, 0, "", "", 0, "timeout"))
        p.join(timeout=5)
        if p.is_alive():
            p.terminate()

    header = ("task\tdomain\tclass\tk\titems_with_uncovered\tuncovered_numbers\tuncovered_words\t"
              "prose_fields\tsample_uncovered_words\tavg_question_chars\terror")
    text = header + "\n" + "\n".join("\t".join(map(str, r)) for r in rows) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")

    doms = sorted({r[1] for r in rows})
    print(f"tasks: {len(rows)}  seed={args.seed}  k={args.k}")
    print(f"{'domain':14s}   A   B   C   X")
    for d in doms:
        c = {x: sum(1 for r in rows if r[1] == d and r[2] == x) for x in "ABCX"}
        print(f"{d:14s} {c['A']:3d} {c['B']:3d} {c['C']:3d} {c['X']:3d}")
    c = {x: sum(1 for r in rows if r[2] == x) for x in "ABCX"}
    print(f"{'TOTAL':14s} {c['A']:3d} {c['B']:3d} {c['C']:3d} {c['X']:3d}")
    print(f"sha256({args.out.name})={hashlib.sha256(text.encode('utf-8')).hexdigest()}")


if __name__ == "__main__":
    main()
