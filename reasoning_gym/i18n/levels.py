"""How far a template file's wording has been checked, read from its `_meta`.

    0  no template file
    1  model draft, model check flagged (or not run)
    2  model check pass, judge = the drafting model
    3  model check pass, judge from a different model family
    4  reviewed by a human (English: upstream wording)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

from . import TEMPLATES_DIR

__all__ = ["file_level", "level", "model_of"]


def model_of(by: Optional[str]) -> str:
    """'model:<repo>@<sha> via ...' -> '<repo>'"""
    if not by or not by.startswith("model:"):
        return ""
    return by[len("model:") :].split("@")[0].split(" ")[0]


def level(meta: dict) -> int:
    reviewed = meta.get("reviewed_by") or ""
    if reviewed.startswith("human:") or reviewed == "upstream":
        return 4
    if meta.get("model_checked") != "pass":
        return 1
    checks = [e for e in meta.get("history") or [] if e.get("event") == "model_check"]
    judge = model_of(checks[-1].get("by")) if checks else ""
    drafter = model_of(meta.get("drafted_by"))
    return 3 if judge and drafter and judge != drafter else 2


def file_level(task: str, lang: str, root: Optional[Path] = None) -> int:
    f = Path(root or TEMPLATES_DIR) / task / f"{lang}.yaml"
    if not f.is_file():
        return 0
    return level(yaml.safe_load(f.read_text(encoding="utf-8")).get("_meta") or {})
