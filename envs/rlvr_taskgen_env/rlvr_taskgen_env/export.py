"""Write rows to `rows.jsonl` + `manifest.json`, and read them back with checks. No `verifiers` import.

The manifest records what is needed to trust a file at load time: SHA-256 and count of the rows,
the package version and git commit that wrote them, the licence of every task, the languages,
the answer-instruction mode, and per (task, language) the row count and the template provenance
(`drafted_by`, judge, `reviewed_by` from the template's `_meta`).

Scoring regenerates each item from `info` (task, lang, seed, size, idx, config), so a file is only
valid with the code that wrote it. `read_export(verify=True)` therefore checks the SHA-256, the
package version, the git commit (when both sides know it) and regenerates one row per
(task, language, seed, size, config) group to compare question and answer.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import yaml

import reasoning_gym
from reasoning_gym.i18n import TEMPLATES_DIR, resolve_language
from reasoning_gym.licences import licence_of, sources_of

from .rows import HASH_SEED_TASKS, SYSTEM_TASK, check_tasks, entry_for, python_hash_seed

__all__ = ["MANIFEST_NAME", "ROWS_NAME", "git_commit", "package_version", "read_export", "write_export"]

ROWS_NAME = "rows.jsonl"
MANIFEST_NAME = "manifest.json"
FORMAT = 2


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def package_version() -> str:
    return reasoning_gym.__version__


def git_commit() -> Optional[str]:
    """HEAD of the checkout `reasoning_gym` is imported from (+"+dirty" if `reasoning_gym/` or `envs/`
    have local changes); None when it is not a git checkout (e.g. installed from a wheel)."""
    root = Path(reasoning_gym.__file__).resolve().parents[1]
    if not (root / ".git").exists():
        return None

    def run(*a):
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True).stdout.strip()

    head = run("rev-parse", "HEAD")
    if not head:
        return None
    dirty = run("status", "--porcelain", "--", "reasoning_gym", "envs")
    return head + ("+dirty" if dirty else "")


def _provenance(task: str, lang: str) -> dict[str, Any]:
    source = resolve_language(lang)  # an alias ("no") reads its target's file ("nb")
    f = TEMPLATES_DIR / task / f"{source}.yaml"
    meta = yaml.safe_load(f.read_text(encoding="utf-8")).get("_meta") or {}
    checks = [e for e in meta.get("history") or [] if e.get("event") == "model_check"]
    alias = {"wording_lang": source} if source != lang else {}
    return {
        **alias,
        "sha256": sha256(f),
        "drafted_by": meta.get("drafted_by"),
        "judge": checks[-1].get("by") if checks else None,
        "model_checked": meta.get("model_checked"),
        "reviewed_by": meta.get("reviewed_by"),
    }


def write_export(
    rows: list[dict], out_dir: str | Path, args: dict[str, Any], task_configs: Optional[dict] = None
) -> dict:
    """Write `rows.jsonl` and `manifest.json` under `out_dir`; return the manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jsonl = out / ROWS_NAME
    with open(jsonl, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    infos = [r["info"] for r in rows]
    pairs = sorted({(i["task"], i["lang"], i["level"]) for i in infos})
    tasks = sorted({t for t, _, _ in pairs})
    instr_langs = sorted({i["instruction_lang"] for i in infos} - {None})
    manifest = {
        "format": FORMAT,
        "rows_sha256": sha256(jsonl),
        "rows": len(rows),
        "package": "rlvr-taskgen",
        "package_version": package_version(),
        "git_commit": git_commit(),
        "python_hash_seed": python_hash_seed(),
        "args": args,
        "task_configs": task_configs or {},
        "answer_instruction": sorted({i["answer_instruction"] for i in infos}),
        "languages": sorted({i["lang"] for i in infos}),
        "tasks": tasks,
        "licences": {t: {"licence": licence_of(t), "sources": dict(sources_of(t))} for t in tasks},
        "rows_per_language": dict(sorted(Counter(i["lang"] for i in infos).items())),
        "rows_per_pair": dict(sorted(Counter(f"{i['task']}/{i['lang']}" for i in infos).items())),
        "instruction_lang": dict(sorted(Counter(str(i["instruction_lang"]) for i in infos).items())),
        "pairs_per_level": dict(sorted(Counter(str(lv) for _, _, lv in pairs).items())),
        "templates": {f"{t}/{l}": {"level": lv, **_provenance(t, l)} for t, l, lv in pairs},
        "instruction_templates": {
            l: _provenance(SYSTEM_TASK, l) for l in instr_langs if (TEMPLATES_DIR / SYSTEM_TASK / f"{l}.yaml").is_file()
        },
    }
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def _paths(path: str | Path) -> tuple[Path, Path]:
    p = Path(path)
    jsonl = p / ROWS_NAME if p.is_dir() else p
    return jsonl, jsonl.parent / MANIFEST_NAME


def _info(r: dict) -> dict:
    return json.loads(r["info"]) if isinstance(r["info"], str) else r["info"]


def read_export(path: str | Path, verify: bool = True, licence_scope: str = "allowlisted") -> list[dict]:
    """Rows of an export (`path` = `rows.jsonl` or its directory), in file order.

    Always: every task must be known, deterministic and inside `licence_scope`.
    `verify=True` also requires `manifest.json` next to the rows and raises ValueError when the
    rows' SHA-256 or count, the package version, or the git commit (when both are known) differ
    from the manifest, or when a regenerated item differs from its row.
    """
    jsonl, manifest_path = _paths(path)
    if not jsonl.is_file():
        raise FileNotFoundError(f"no rows file at {jsonl}")
    if verify:
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"no {MANIFEST_NAME} next to {jsonl}; write the file with rlvr_tools/export_jsonl.py "
                "or pass verify_manifest=False"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        problems = []
        got = sha256(jsonl)
        if got != manifest.get("rows_sha256"):
            problems.append(f"rows SHA-256 {got} != manifest {manifest.get('rows_sha256')}")
        if manifest.get("package_version") != package_version():
            problems.append(
                f"written by package version {manifest.get('package_version')}, installed {package_version()}"
            )
        here = git_commit()
        if manifest.get("git_commit") and here and manifest["git_commit"] != here:
            problems.append(f"written at git commit {manifest['git_commit']}, code is at {here}")
        hashed = sorted(set(manifest.get("tasks") or []) & HASH_SEED_TASKS)
        if hashed and manifest.get("python_hash_seed") != python_hash_seed():
            problems.append(
                f"tasks {hashed} need PYTHONHASHSEED={manifest.get('python_hash_seed')} as at export, "
                f"this process has {python_hash_seed()}"
            )
        if problems:
            raise ValueError(
                f"{jsonl} does not match {manifest_path}: " + "; ".join(problems) + ". "
                "Re-export, or pass verify_manifest=False to load it anyway."
            )

    with open(jsonl, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if verify and len(rows) != manifest.get("rows"):
        raise ValueError(f"{jsonl} has {len(rows)} rows, manifest says {manifest.get('rows')}")
    check_tasks(sorted({_info(r)["task"] for r in rows}), licence_scope)

    if verify:
        seen = set()
        for r in rows:
            i = _info(r)
            key = (i["task"], i["lang"], i.get("wording_lang"), i["seed"], i["size"], i.get("config"))
            if key in seen:
                continue
            seen.add(key)
            entry = entry_for(i)
            gold = "" if entry.get("answer") is None else str(entry.get("answer"))
            if entry["question"] != r["question"] or gold != r["answer"]:
                raise ValueError(
                    f"row {i['task']}/{i['lang']} idx {i['idx']} differs from the item this code regenerates "
                    "(scoring would use the wrong item). Re-export, or pass verify_manifest=False."
                )
    return rows
