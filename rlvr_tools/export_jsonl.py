"""Write the environment's rows to a jsonl file plus a manifest, for audit and reproducible runs.

    python rlvr_tools/export_jsonl.py --languages it,de --n 100 --seed 42 [--tasks a,b] [--min-level 2]

Output (default `_local/out/export/`): `rows.jsonl` (one row per line: question, answer,
info) and `manifest.json` (git commit, arguments, counts per language and level, SHA-256
of every template file used and of `rows.jsonl`). Prints the SHA-256 of `rows.jsonl`.
The environment reads the file back with `dataset_path=`.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "envs" / "rlvr_taskgen_env"))
from reasoning_gym import __version__  # noqa: E402
from reasoning_gym.i18n import TEMPLATES_DIR  # noqa: E402
from rlvr_taskgen_env.rows import build_rows  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    head = run("rev-parse", "HEAD")
    dirty = run("status", "--porcelain", "--", "reasoning_gym", "envs")
    return head + ("+dirty" if dirty else "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="all", help="comma list or 'all' (every converted task)")
    ap.add_argument("--languages", default="all", help="comma list or 'all' (release languages)")
    ap.add_argument("--n", type=int, default=100, help="items per (task, language)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-level", type=int, default=2, help="1 flagged, 2/3 model-checked, 4 human/upstream")
    ap.add_argument("--task-configs", default=None, help="JSON file: {task: {config overrides}}")
    ap.add_argument("--system-prompt", default="auto",
                    help="'auto' (row language when translated, else English), 'en', or 'none'")
    ap.add_argument("--out", default=str(ROOT / "_local" / "out" / "export"))
    a = ap.parse_args()

    task_configs = json.loads(Path(a.task_configs).read_text(encoding="utf-8")) if a.task_configs else None
    sp = None if a.system_prompt == "none" else a.system_prompt
    if sp not in (None, "auto", "en"):
        sys.exit("--system-prompt must be auto, en or none")
    rows = build_rows(a.tasks, a.languages, a.n, a.seed, a.min_level, task_configs, system_prompt=sp)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jsonl = out / "rows.jsonl"
    with open(jsonl, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    pairs = sorted({(r["info"]["task"], r["info"]["lang"], r["info"]["level"]) for r in rows})
    manifest = {
        "rows_sha256": sha256(jsonl),
        "rows": len(rows),
        "git_commit": git_commit(),
        "reasoning_gym_version": __version__,
        "args": {k: v for k, v in vars(a).items() if k != "out"},
        "task_configs": task_configs or {},
        "tasks": len({t for t, _, _ in pairs}),
        "rows_per_language": dict(sorted(Counter(r["info"]["lang"] for r in rows).items())),
        "system_prompt_lang": dict(sorted(Counter(str(r["info"]["system_prompt_lang"]) for r in rows).items())),
        "system_prompt_templates": {
            l: sha256(TEMPLATES_DIR / "system_prompt" / f"{l}.yaml")
            for l in sorted({r["info"]["system_prompt_lang"] for r in rows} - {None, "custom"})
        },
        "pairs_per_level": dict(sorted(Counter(str(lv) for _, _, lv in pairs).items())),
        "templates": {f"{t}/{l}": {"level": lv, "sha256": sha256(TEMPLATES_DIR / t / f"{l}.yaml")} for t, l, lv in pairs},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"rows={len(rows)} tasks={manifest['tasks']} pairs={len(pairs)} levels={manifest['pairs_per_level']}")
    print(f"sha256={manifest['rows_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
