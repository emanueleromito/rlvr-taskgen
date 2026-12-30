"""Print how far each task is in each language (the counts quoted in docs/STATUS.md).

Everything is read from the template files' _meta; nothing is written. Levels per
(task, language):
  0  no template file
  1  model draft, model check flagged (or not run)
  2  model check pass, judge = the drafting model
  3  model check pass, judge from a different model family
  4  reviewed by a human

    python rlvr_tools/wording_status.py [--table]

--table also prints one row per task.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reasoning_gym.factory import DATASETS  # noqa: E402
from reasoning_gym.i18n.languages import RELEASE_LANGUAGES  # noqa: E402
from reasoning_gym.i18n.levels import level  # noqa: E402

TEMPLATES = ROOT / "reasoning_gym" / "i18n" / "templates"
LANGS = sorted(RELEASE_LANGUAGES - {"en"})
SYMBOL = {0: "·", 1: "1", 2: "2", 3: "3", 4: "4"}


def task_status(task: str) -> dict[str, int]:
    d = TEMPLATES / task
    if not (d / "en.yaml").exists():
        return {}
    out = {}
    for lang in LANGS:
        f = d / f"{lang}.yaml"
        out[lang] = level(yaml.safe_load(f.read_text(encoding="utf-8"))["_meta"]) if f.exists() else 0
    return out


def build(table: bool) -> str:
    status = {t: task_status(t) for t in sorted(DATASETS)}
    converted = [t for t in status if status[t]]
    lv = [status[t][l] for t in converted for l in LANGS]
    n = {k: sum(1 for x in lv if x == k) for k in (0, 1, 2, 3, 4)}
    L = [
        f"tasks {len(DATASETS)}, converted {len(converted)}",
        f"files {len(lv) - n[0]}: flagged {n[1]}, passed same-model judge {n[2]}, "
        f"passed second-family judge {n[3]}, human-reviewed {n[4]}; no file {n[0]}",
        "not converted: " + ", ".join(t for t in status if not status[t]),
    ]
    if table:
        L += ["", "levels: . no file, 1 flagged, 2/3 passed, 4 reviewed", "task " + " ".join(LANGS)]
        L += [f"{t} " + " ".join(SYMBOL[status[t][l]].replace("·", ".") for l in LANGS) for t in converted]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true")
    text = build(ap.parse_args().table)
    print(text, end="")
    print(f"sha256={hashlib.sha256(text.encode('utf-8')).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
