"""Licence of each task's data and code sources, read from `licences.yaml` next to this file.

Ids are SPDX-style (`Apache-2.0`, `CC-BY-SA-4.0`, ...) `public-domain-US`, or `unknown` when
no clear licence was found for a source. A task's licence is that of its most restrictive source.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

__all__ = ["ALLOWED_LICENCES", "is_allowlisted", "licence_of", "sources_of", "task_licences"]

LICENCES_FILE = Path(__file__).with_name("licences.yaml")

# Allow-list for licence_scope="allowlisted": a task passes only if every one of its sources has one of these ids.
ALLOWED_LICENCES = frozenset(
    {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC", "CC0-1.0", "CC-BY-4.0", "CDLA-Permissive-2.0"}
)

# Most restrictive last; any id not listed (and `unknown`) ranks above all of them.
_RANK = {lic: 0 for lic in ALLOWED_LICENCES} | {
    "public-domain-US": 1,
    "CC-BY-2.0-FR": 2,
    "CC-BY-SA-4.0": 3,
    "GFDL-1.2": 4,
    "GPL-3.0": 5,
}
_IMPLIED = "repo"


@lru_cache(maxsize=1)
def _load() -> tuple[dict, dict]:
    with open(LICENCES_FILE, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["sources"], data["tasks"]


def task_licences() -> dict[str, list[str]]:
    """Task name -> names of its listed sources (the implied `repo` source not included)."""
    return {t: list(s) for t, s in _load()[1].items()}


def sources_of(task: str) -> list[tuple[str, str]]:
    """(source name, licence id) for every source of `task`, `repo` first. KeyError if the task has no entry."""
    sources, tasks = _load()
    names = [_IMPLIED] + list(tasks[task])
    return [(name, sources[name]["licence"]) for name in names]


def licence_of(task: str) -> str:
    """Licence id of the most restrictive source of `task`; on a tie the listed source wins over `repo`
    (so a task built on MIT code reports MIT, a repo-only task Apache-2.0)."""
    ids = [lic for _, lic in reversed(sources_of(task))]
    return max(ids, key=lambda lic: _RANK.get(lic, len(_RANK) + 1))


def is_allowlisted(task: str) -> bool:
    return all(lic in ALLOWED_LICENCES for _, lic in sources_of(task))
