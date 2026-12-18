"""How often a model copies the system prompt's placeholder ("answer here") instead of answering.

Reads completions.jsonl from eval_lang_gap.py. The placeholder per language is the text between
<answer> and </answer> in that language's system prompt template. A completion counts as a copy
when its answer tag (or, if there is none, its text after </think>) contains the placeholder.

    python experiments/multilingual-rl/code/placeholder_copy.py _local/out/modal_eval/think_0.6b/completions.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
TEMPLATES = ROOT / "reasoning_gym" / "i18n" / "templates" / "system_prompt"
ENGLISH = "answer here"


def placeholders() -> dict[str, str]:
    out = {"en": ENGLISH}
    for f in sorted(TEMPLATES.glob("*.yaml")):
        text = yaml.safe_load(f.read_text(encoding="utf-8"))["default"]
        m = re.search(r"<answer>(.*?)</answer>", text, re.S)
        if m:
            out[f.stem] = m.group(1).strip()
    return out


def is_copy(rec: dict, ph: str) -> bool:
    ph = ph.casefold()
    if rec.get("extracted") is not None:
        return ph in rec["extracted"].casefold()
    tail = (rec.get("completion") or "").split("</think>")[-1]
    return ph in tail.casefold()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("completions", type=Path)
    p.add_argument("--seed", type=int, default=42, help="unused (no sampling); kept for the repo convention")
    a = p.parse_args(argv)
    ph = placeholders()
    n, copies, ok_rest, n_rest = (defaultdict(int) for _ in range(4))
    for line in a.completions.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        lang = r["lang"]
        n[lang] += 1
        if lang in ph and is_copy(r, ph[lang]):
            copies[lang] += 1
        else:
            n_rest[lang] += 1
            ok_rest[lang] += r["score_lenient"] or 0
    result = {
        lang: {
            "items": n[lang],
            "placeholder": ph.get(lang),
            "copy_rate": round(copies[lang] / n[lang], 4),
            "accuracy_without_copies": round(ok_rest[lang] / n_rest[lang], 4) if n_rest[lang] else None,
        }
        for lang in sorted(n)
    }
    blob = json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True)
    print(blob)
    print("sha256=" + hashlib.sha256(blob.encode("utf-8")).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
