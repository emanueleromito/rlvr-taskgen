"""Shape of the replies of each run: answer tag, length of the working, language of the reply.

    python experiments/multilingual-rl/code/reply_shape.py base=out/none/eval \
        english-only=out/en-s1/eval,out/en-s2/eval all-languages=out/multi-s1/eval,out/multi-s2/eval

Each directory holds `completions.jsonl` from eval_lang_gap.py, run with `--lid`. The directories of
a run are pooled. The reply language is fastText's label for the whole reply. "Prompt language" is an
exact match of that label with the prompt's language code, so it undercounts languages fastText
labels differently (for example Norwegian Bokmal, `nb` here and `no` there). Language shares are
taken over non-English prompts with a label. Prints a markdown table and its SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path


def rows(dirs: str) -> list[dict]:
    out = []
    for d in dirs.split(","):
        with open(Path(d) / "completions.jsonl", encoding="utf-8") as f:
            out += [json.loads(line) for line in f]
    return out


def share(xs: list[bool]) -> str:
    return f"{sum(xs) / len(xs):.3f}" if xs else "n/a"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="name=dir[,dir...]")
    ap.add_argument("--min-chars", type=int, default=50, help="working shorter than this counts as short")
    a = ap.parse_args(argv)
    lines = [
        "| run | replies | answer tag | median working (chars) | short working | non-English prompts: "
        "reply in prompt language | reply in English |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, dirs in (r.split("=", 1) for r in a.runs):
        rs = rows(dirs)
        chars = [r["reasoning_chars"] for r in rs if r.get("reasoning_chars") is not None]
        other = [r for r in rs if r["lang"] != "en" and r.get("lid")]
        lines.append(
            f"| {name} | {len(rs)} | {share([r['extracted'] is not None for r in rs])} | "
            f"{statistics.median(chars) if chars else 'n/a'} | {share([c < a.min_chars for c in chars])} | "
            f"{share([r['lid'] == r['lang'] for r in other])} | {share([r['lid'] == 'en' for r in other])} |"
        )
    table = "\n".join(lines)
    print(table)
    print("sha256=" + hashlib.sha256(table.encode("utf-8")).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
