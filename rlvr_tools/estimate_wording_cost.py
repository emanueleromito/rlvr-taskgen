"""Estimate the cost of a wording-harness run from past spend in the ledger.

Fit: for every task whose drafter calls in `_local/out/llm_ledger.jsonl` are all `--fit-model`
(default Mistral Large 3), cost per language = (uncached ledger cost for that task, drafter +
judge, including repairs and failed attempts) / (languages it ran for). Relate that to the
characters of the task's English strings (en.yaml without _meta). The estimate for a new task
is chars x (cost per char) at the median and the 90th percentile of the fitted tasks, times the
number of languages. A fit, not a quote: real runs went up to ~35% above it on small tasks.

    python rlvr_tools/estimate_wording_cost.py --tasks a,b --langs 35 --seed 42
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TPL = ROOT / "reasoning_gym/i18n/templates"


def en_chars(task: str) -> int:
    data = yaml.safe_load((TPL / task / "en.yaml").read_text(encoding="utf-8"))
    data.pop("_meta", None)

    def walk(o):
        if isinstance(o, dict):
            return sum(walk(v) + len(str(k)) for k, v in o.items())
        if isinstance(o, list):
            return sum(walk(v) for v in o)
        return len(str(o))

    return walk(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="comma-separated tasks to estimate, or name=langs pairs")
    ap.add_argument("--langs", type=int, default=35, help="languages per task unless given as task=n")
    ap.add_argument("--ledger", default=str(ROOT / "_local/out/llm_ledger.jsonl"))
    ap.add_argument("--fit-model", default="mistralai/mistral-large-2512")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cost = defaultdict(float)
    langs = defaultdict(set)
    drafters = defaultdict(set)
    for line in open(args.ledger, encoding="utf-8"):
        e = json.loads(line)
        parts = e["tag"].split("/")
        if len(parts) < 3:
            continue
        task, lang = parts[0], parts[1]
        if not e.get("cache_hit"):
            cost[task] += e.get("cost") or 0.0
        langs[task].add(lang)
        if not e["model"].startswith("qwen/"):
            drafters[task].add(e["model"])
    fit = []
    for task in sorted(cost):
        if drafters[task] != {args.fit_model} or not (TPL / task / "en.yaml").exists():
            continue
        fit.append((cost[task] / len(langs[task]) / en_chars(task), task))
    fit.sort()
    med = fit[len(fit) // 2][0]
    p90 = fit[min(len(fit) - 1, int(len(fit) * 0.9))][0]
    lines = [f"fit_tasks={len(fit)} usd_per_char_per_lang median={med:.3e} p90={p90:.3e}"]
    tot_m = tot_p = 0.0
    for spec in args.tasks.split(","):
        task, _, n = spec.partition("=")
        n = int(n) if n else args.langs
        ch = en_chars(task)
        m, p = ch * med * n, ch * p90 * n
        tot_m += m
        tot_p += p
        lines.append(f"{task} chars={ch} langs={n} est_median=${m:.4f} est_p90=${p:.4f}")
    lines.append(f"TOTAL est_median=${tot_m:.4f} est_p90=${tot_p:.4f}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    print("sha256=" + hashlib.sha256(text.encode("utf-8")).hexdigest())


if __name__ == "__main__":
    main()
