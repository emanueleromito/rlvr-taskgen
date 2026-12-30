"""Gap to English per language for two or more runs, as a table and as a figure.

    python experiments/multilingual-rl/code/plot_languages.py \
        english-only=out/en-s1/eval,out/en-s2/eval all-languages=out/multi-s1/eval,out/multi-s2/eval \
        --out experiments/multilingual-rl/report/languages.pdf

Each directory holds `completions.jsonl` from eval_lang_gap.py. A language's gap is its accuracy
minus English accuracy, as a mean over the tasks the language has (every task weighs the same),
averaged over the directories of the run. Languages are sorted by the first run. The figure joins
the first two runs with a line per language. Needs matplotlib.
Prints the table and its SHA-256; the figure is drawn from the table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

COLOURS = ("#257de0", "#f47230", "#00b894")
MARKERS = ("o", "^", "s")


def gaps(d: Path, field: str) -> dict[str, float]:
    cells = defaultdict(list)
    with open(d / "completions.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cells[(r["lang"], r["task"])].append(float(r[field]))
    acc = {k: sum(xs) / len(xs) for k, xs in cells.items()}
    per = defaultdict(list)
    for (lang, task), x in acc.items():
        if lang != "en" and ("en", task) in acc:
            per[lang].append(x - acc[("en", task)])
    return {lang: sum(xs) / len(xs) for lang, xs in per.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="name=dir[,dir...] (at most three runs)")
    ap.add_argument("--field", default="score")
    ap.add_argument("--out", help="figure file (pdf or png); no figure without it")
    ap.add_argument("--width", type=float, default=3.03, help="inches")
    ap.add_argument("--height", type=float, default=2.0, help="inches")
    a = ap.parse_args(argv)
    acc = {}
    for name, dirs in (r.split("=", 1) for r in a.runs):
        per = [gaps(Path(d), a.field) for d in dirs.split(",")]
        acc[name] = {lang: sum(p[lang] for p in per) / len(per) for lang in per[0]}
    names = list(acc)[:3]
    langs = sorted(acc[names[0]], key=lambda lang: (-acc[names[0]][lang], lang))
    lines = ["| language | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    lines += [f"| {lang} | " + " | ".join(f"{acc[n][lang]:+.3f}" for n in names) + " |" for lang in langs]
    table = "\n".join(lines)
    print(table)
    print("sha256=" + hashlib.sha256(table.encode("utf-8")).hexdigest())
    if not a.out:
        return 0

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.5,
        }
    )
    fig, ax = plt.subplots(figsize=(a.width, a.height))
    xs = range(len(langs))
    if len(names) > 1:
        ax.vlines(
            xs,
            [acc[names[0]][g] for g in langs],
            [acc[names[1]][g] for g in langs],
            color="#b0b0b0",
            linewidth=0.6,
            zorder=1,
        )
    for n, colour, marker in zip(names, COLOURS, MARKERS):
        ax.scatter(
            xs,
            [acc[n][g] for g in langs],
            s=9,
            color=colour,
            marker=marker,
            linewidths=0,
            label=n.replace("-", " ").capitalize().replace("english", "English"),
            zorder=2,
        )
    ax.set_xticks(list(xs))
    ax.set_xticklabels(langs, rotation=90, fontsize=5.5)
    ax.axhline(0, color="#666666", linewidth=0.6, zorder=1)
    ax.set_xlim(-0.8, len(langs) - 0.2)
    ax.set_ylabel("Gap to English")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, width=0.4, pad=1.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="lower left", handletextpad=0.2, borderaxespad=0.2)
    fig.tight_layout(pad=0.2)
    fig.savefig(a.out, metadata={"CreationDate": None} if a.out.endswith(".pdf") else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
