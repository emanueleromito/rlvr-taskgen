"""Compare runs with confidence intervals: English accuracy, mean non-English accuracy and the gap.

    python experiments/multilingual-rl/code/bootstrap_runs.py \
        base=out/none/eval english-only=out/en-s1/eval,out/en-s2/eval,out/en-s3/eval \
        all-languages=out/multi-s1/eval,out/multi-s2/eval,out/multi-s3/eval

Each run is a name and one directory per training seed; each directory holds `completions.jsonl` from
eval_lang_gap.py or eval_gsm8kx.py. All runs must have been evaluated on the same items.

A language's gap is its accuracy minus English accuracy on the tasks both have; a run's gap is the
mean over languages. Accuracies are means over tasks, so every task weighs the same.

Intervals are 95% percentile intervals from a two-level bootstrap: each draw resamples the training
seeds of every run and the problems (a problem is one (task, idx), shown in every language, so all
its languages are drawn together). The same problems are drawn for every run, which makes the
differences between runs paired. With one seed per run the interval covers the problems only.
Prints a markdown table and its SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ("en", "non_en", "gap")


def load(d: Path, field: str) -> dict:
    """{(task, idx): {lang: score}} for one eval directory."""
    out = defaultdict(dict)
    with open(d / "completions.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[(r["task"], r["idx"])][r["lang"]] = r[field]
    return dict(out)


class Seed:
    """Scores of one eval directory as arrays: problems x languages, plus a tasks x problems one-hot."""

    def __init__(self, scores: dict, problems: list[tuple], langs: list[str]):
        tasks = sorted({t for t, _ in problems})
        self.onehot = np.array([[float(p[0] == t) for p in problems] for t in tasks])
        self.have = np.array([[float(lang in scores[p]) for lang in langs] for p in problems])
        self.score = np.array([[float(scores[p].get(lang, 0.0)) for lang in langs] for p in problems])
        self.en = langs.index("en")

    def metrics(self, weight: np.ndarray) -> np.ndarray:
        """(English, non-English mean, mean gap) with each problem counted `weight` times."""
        tw = self.onehot * weight
        with np.errstate(invalid="ignore", divide="ignore"):
            acc = (tw @ self.score) / (tw @ self.have)  # tasks x languages, nan where a language lacks the task
        en = acc[:, self.en]
        other = np.delete(acc, self.en, axis=1)
        gap = other - en[:, None]
        return np.array([np.nanmean(en), np.nanmean(np.nanmean(other, axis=0)), np.nanmean(np.nanmean(gap, axis=0))])


def run_metrics(seeds: list[Seed], weight: np.ndarray) -> np.ndarray:
    return np.mean([s.metrics(weight) for s in seeds], axis=0)


def interval(xs: list[float]) -> tuple[float, float]:
    xs = sorted(xs)
    return xs[int(0.025 * len(xs))], xs[min(len(xs) - 1, int(0.975 * len(xs)))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="name=dir[,dir...] (one directory per training seed)")
    ap.add_argument("--field", default="score", help="score or score_lenient")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    raw = {n: [load(Path(d), a.field) for d in ds.split(",")] for n, ds in (r.split("=", 1) for r in a.runs)}
    names = list(raw)
    problems = sorted(raw[names[0]][0])
    for n, seeds in raw.items():
        for s in seeds:
            if sorted(s) != problems:
                raise SystemExit(f"{n}: evaluated on different items than {names[0]}")
    langs = sorted({lang for p in problems for lang in raw[names[0]][0][p]})
    runs = {n: [Seed(s, problems, langs) for s in seeds] for n, seeds in raw.items()}

    ones = np.ones(len(problems))
    point = {n: dict(zip(METRICS, run_metrics(runs[n], ones))) for n in names}
    rng = np.random.default_rng(a.seed)
    draws = {n: [] for n in names}
    for _ in range(a.draws):
        weight = np.bincount(rng.integers(len(problems), size=len(problems)), minlength=len(problems)).astype(float)
        for n in names:
            seeds = [runs[n][i] for i in rng.integers(len(runs[n]), size=len(runs[n]))]
            draws[n].append(dict(zip(METRICS, run_metrics(seeds, weight))))

    def cell(n, m, ref=None):
        if ref is None:
            lo, hi = interval([d[m] for d in draws[n]])
            return f"{point[n][m]:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        lo, hi = interval([d[m] - e[m] for d, e in zip(draws[n], draws[ref])])
        return f"{point[n][m] - point[ref][m]:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    lines = [
        f"problems={len(problems)} draws={len(draws[names[0]])} field={a.field} seed={a.seed}",
        "",
        "| run | seeds | English | non-English mean | mean gap to English |",
        "|---|---|---|---|---|",
    ]
    for n in names:
        lines.append(f"| {n} | {len(runs[n])} | " + " | ".join(cell(n, m) for m in METRICS) + " |")
    lines += [
        "",
        "Differences (row minus column run), same problems drawn for both:",
        "",
        "| run | minus | English | non-English mean | mean gap to English |",
        "|---|---|---|---|---|",
    ]
    for i, n in enumerate(names):
        for ref in names[:i]:
            lines.append(f"| {n} | {ref} | " + " | ".join(cell(n, m, ref) for m in METRICS) + " |")
    table = "\n".join(lines)
    print(table)
    print("sha256=" + hashlib.sha256(table.encode("utf-8")).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
