"""Probe the non-English path of word_ladder and group_anagrams for every language with a word list.

Per language: word_ladder words and pair-set (largest connected component) size at lengths 3, 4, 5,
how many of `--n` items score 1.0 with their own gold answer, mean chain length; group_anagrams
number of anagram groups and gold-score count. Templates are English copies (wording does not
matter here). Prints the table and a SHA-256 of it.

    PYTHONPATH=".;_local/stubs" python rlvr_tools/probe_word_tasks.py --seed 42
"""
import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path

import reasoning_gym
import reasoning_gym.i18n as i18n
from reasoning_gym.i18n.languages import RELEASE_LANGUAGES
from reasoning_gym.i18n.words import has_words

TASKS = ("word_ladder", "group_anagrams")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n", type=int, default=50)
    args = p.parse_args()
    langs = sorted(lang for lang in RELEASE_LANGUAGES - {"en"} if has_words(lang))
    tmp = Path(tempfile.mkdtemp())
    for task in TASKS:
        (tmp / task).mkdir()
        for lang in langs + ["en"]:
            shutil.copy(i18n.TEMPLATES_DIR / task / "en.yaml", tmp / task / f"{lang}.yaml")
    i18n.TEMPLATES_DIR = tmp
    rows = []
    for lang in ["en"] + langs:
        row = [lang]
        for L in (3, 4, 5):
            ds = reasoning_gym.create_dataset("word_ladder", size=args.n, seed=args.seed, language=lang,
                                              min_word_length=L, max_word_length=L)
            items = [ds[i] for i in range(args.n)]
            ok = sum(ds.score_answer(x["answer"], x) == 1.0 for x in items)
            mean = sum(x["metadata"]["chain_length"] for x in items) / args.n
            row.append(f"L{L} words={len(ds.word_sets[L])} pairs={len(ds._pair_sets[L])} ok={ok}/{args.n} chain={mean:.1f}")
        ga = reasoning_gym.create_dataset("group_anagrams", size=args.n, seed=args.seed, language=lang)
        ok = sum(ga.score_answer(x["answer"], x) == 1.0 for x in ga)
        row.append(f"anagram_groups={len(ga.anagrams)} ok={ok}/{args.n}")
        rows.append("  ".join(row))
    text = "\n".join(rows) + "\n"
    print(text, end="")
    print("sha256=" + hashlib.sha256(text.encode("utf-8")).hexdigest())
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
