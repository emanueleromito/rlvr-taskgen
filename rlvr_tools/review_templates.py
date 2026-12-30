#!/usr/bin/env python3
"""Record a human review of one template file in its _meta (WORDING.md, "Trace").

The reviewer edits the strings in reasoning_gym/i18n/templates/<task>/<lang>.yaml by hand (or
not at all), then runs this. It compares the strings with the last committed version (git HEAD),
appends a human_review event to _meta.history (accepted, or edited with from/to per string),
and sets reviewed_by. No model is called.

Usage:
  <python> rlvr_tools/review_templates.py --task basic_arithmetic --lang sl --by human:XY [--note "..."]
Prints the event and the SHA-256 of the new file.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rlvr_tools"))
from check_templates import compare  # noqa: E402
from wording_harness import TEMPLATES, flatten  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--lang", required=True)
    p.add_argument("--by", required=True, help="human:<initials>")
    p.add_argument("--note", default="")
    a = p.parse_args()
    if not a.by.startswith("human:") or len(a.by) <= len("human:"):
        sys.exit("--by must be human:<initials>; only people review (a model check is not a review)")

    f = TEMPLATES / a.task / f"{a.lang}.yaml"
    data = yaml.safe_load(f.read_text(encoding="utf-8"))
    meta = data.pop("_meta")
    rel = f.relative_to(ROOT).as_posix()
    head = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    old = yaml.safe_load(head.stdout) if head.returncode == 0 else {}
    old.pop("_meta", None)

    en = yaml.safe_load((TEMPLATES / a.task / "en.yaml").read_text(encoding="utf-8"))
    en.pop("_meta", None)
    errs: list[str] = []
    compare(en, data, rel, errs, [], a.lang)
    if errs:
        sys.exit("structure errors, fix before recording a review:\n" + "\n".join(errs))

    now, before = dict(flatten(data)), dict(flatten(old))
    changes = [{"path": k, "from": before.get(k), "to": v} for k, v in now.items() if before.get(k) != v]
    event = {
        "event": "human_review",
        "date": dt.date.today().isoformat(),
        "by": a.by,
        "result": "edited" if changes else "accepted",
    }
    if changes:
        event["changes"] = changes
    if a.note:
        event["note"] = a.note
    meta.setdefault("history", []).append(event)
    meta["reviewed_by"] = a.by
    notes = meta.get("notes") or ""
    if notes.startswith("Unreviewed. "):
        meta["notes"] = notes[len("Unreviewed. ") :]
    out = yaml.safe_dump({"_meta": meta, **data}, allow_unicode=True, sort_keys=False, width=100)
    f.write_text(out, encoding="utf-8", newline="\n")
    print(json.dumps(event, ensure_ascii=False))
    print("sha256", hashlib.sha256(out.encode("utf-8")).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
