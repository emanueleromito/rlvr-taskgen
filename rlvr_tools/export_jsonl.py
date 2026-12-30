"""Write the environment's rows to a jsonl file plus a manifest: the recommended way to feed prime-rl.

    python rlvr_tools/export_jsonl.py --languages it,de --n 100 --seed 42 [--tasks a,b] [--min-level 2]

Output (default `_local/out/export/`): `rows.jsonl` (one row per line: prompt, question, answer,
info) and `manifest.json` (rows SHA-256 and count, package version, git commit, arguments,
licence per task, languages, answer-instruction mode, rows per (task, language), template
provenance). Prints the SHA-256 of `rows.jsonl`. The environment reads the directory (or the
file) back with `dataset_path=` and checks it against the manifest.

Tasks default to the env's default set (converted, deterministic, licence-allowlisted).
Non-deterministic tasks (codeio) are refused: their rows could not be scored by regeneration.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "envs" / "rlvr_taskgen_env"))
from rlvr_taskgen_env.export import write_export  # noqa: E402
from rlvr_taskgen_env.rows import ANSWER_INSTRUCTIONS, LICENCE_SCOPES, build_rows  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="all", help="comma list or 'all' (the default task set)")
    ap.add_argument("--languages", default="all", help="comma list or 'all' (release languages)")
    ap.add_argument("--n", type=int, default=100, help="items per (task, language)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-level", type=int, default=2, help="1 flagged, 2/3 model-checked, 4 human/upstream")
    ap.add_argument("--task-configs", default=None, help="JSON file: {task: {config overrides}}")
    ap.add_argument(
        "--answer-instruction",
        default="user",
        choices=ANSWER_INSTRUCTIONS,
        help="where the <answer> format instruction goes: end of the user message, system message, nowhere",
    )
    ap.add_argument(
        "--system-prompt", default="", help="system message text (verbatim); empty = none. Legacy: 'auto', 'en', 'none'"
    )
    ap.add_argument("--licence-scope", default="allowlisted", choices=LICENCE_SCOPES)
    ap.add_argument("--out", default=str(ROOT / "_local" / "out" / "export"))
    a = ap.parse_args()

    task_configs = json.loads(Path(a.task_configs).read_text(encoding="utf-8")) if a.task_configs else None
    legacy = a.system_prompt in ("auto", "en")
    rows = build_rows(
        a.tasks,
        a.languages,
        a.n,
        a.seed,
        a.min_level,
        task_configs,
        system_prompt=a.system_prompt or None,
        answer_instruction=None if legacy else a.answer_instruction,
        licence_scope=a.licence_scope,
    )
    args = {k: v for k, v in vars(a).items() if k != "out"}
    m = write_export(rows, a.out, args, task_configs)
    print(
        f"rows={m['rows']} tasks={len(m['tasks'])} languages={len(m['languages'])} pairs={len(m['templates'])} "
        f"levels={m['pairs_per_level']}"
    )
    print(f"sha256={m['rows_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
