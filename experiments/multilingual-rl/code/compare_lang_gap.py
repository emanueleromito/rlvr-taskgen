"""Compare eval_lang_gap.py summaries of several models in one table (markdown).

    python experiments/multilingual-rl/code/compare_lang_gap.py qwen3-0.6b=_local/out/modal_eval/think_0.6b \
        qwen3-1.7b=_local/out/modal_eval/think_1.7b qwen3-4b=_local/out/modal_eval/think_4b

Each directory needs summary.json; placeholder_copy.txt (from placeholder_copy.py) is used when present.
Rows are languages sorted by the last model's gap to English (lenient scoring). Prints a SHA-256 of the table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def load(d: Path) -> tuple[dict, dict]:
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    pc = {}
    f = d / "placeholder_copy.txt"
    if f.exists():
        blob = f.read_text(encoding="utf-8").rsplit("sha256=", 1)[0]
        pc = {k: v["copy_rate"] for k, v in json.loads(blob).items()}
    return s, pc


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+", help="name=directory")
    p.add_argument("--seed", type=int, default=42, help="unused (no sampling); kept for the repo convention")
    a = p.parse_args(argv)
    runs = [(n, *load(Path(d))) for n, d in (r.split("=", 1) for r in a.runs)]
    last = runs[-1][1]["gap_to_english_lenient"]
    langs = ["en"] + sorted(last, key=lambda l: last[l])
    head = ["lang"] + [f"{n} acc" for n, *_ in runs] + [f"{n} gap" for n, *_ in runs] + \
           [f"{n} copy" for n, *_ in runs]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for l in langs:
        acc = [f"{s['accuracy_per_language_lenient'].get(l, float('nan')):.2f}" for _, s, _ in runs]
        gap = ["" if l == "en" else f"{s['gap_to_english_lenient'].get(l, float('nan')):+.2f}" for _, s, _ in runs]
        cp = [f"{pc[l]:.2f}" if l in pc else "" for _, _, pc in runs]
        lines.append("| " + " | ".join([l] + acc + gap + cp) + " |")
    lines.append("")
    for n, s, _ in runs:
        g = list(s["gap_to_english_lenient"].values())
        lines.append(f"{n}: items={s['items']} en={s['accuracy_per_language_lenient']['en']:.2f} "
                     f"mean_gap={sum(g) / len(g):+.3f} langs_below_-0.10={sum(x < -0.10 for x in g)} "
                     f"total_output_tokens={s['total_output_tokens']} "
                     f"max_truncated_rate={max(s['truncated_rate'].values()):.2f}")
    table = "\n".join(lines)
    print(table)
    print("sha256=" + hashlib.sha256(table.encode("utf-8")).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
