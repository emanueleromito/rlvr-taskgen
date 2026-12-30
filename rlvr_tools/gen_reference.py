"""Print the markdown reference tables of docs/REFERENCE.md (licences, languages, environment arguments).

    python rlvr_tools/gen_reference.py [--section all|licences|languages|args] [--seed 42]

Everything is read from the code and data of this checkout: `reasoning_gym/licences.yaml`,
`reasoning_gym/licences.py`, the template files under `reasoning_gym/i18n/templates/`, and the
signature, docstring and metrics of `envs/rlvr_taskgen_env/rlvr_taskgen_env/__init__.py`.
No network, no randomness (`--seed` is accepted for the OpenEuroLLM convention and is not used).
Prints the tables, then the SHA-256 of the printed tables on the last line.
Paste the tables between `<!-- reference:begin -->` and `<!-- reference:end -->` in docs/REFERENCE.md
(`--section args` gives the argument and metric tables for the environment README, if needed).
"""

import argparse
import ast
import hashlib
import inspect
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "envs" / "rlvr_taskgen_env"))

from rlvr_taskgen_env import load_environment  # noqa: E402
from rlvr_taskgen_env.rows import (  # noqa: E402
    ANSWER_INSTRUCTIONS,
    BENCHMARK_EVAL_TASKS,
    HASH_SEED_TASKS,
    LICENCE_SCOPES,
    NON_DETERMINISTIC_TASKS,
    SYSTEM_TASK,
    answer_instruction_for,
    default_tasks,
)

from reasoning_gym.factory import DATASETS  # noqa: E402
from reasoning_gym.i18n import ALIASES, BANNED, RELEASE_LANGUAGES, TEMPLATES_DIR  # noqa: E402
from reasoning_gym.i18n.levels import file_level, level  # noqa: E402
from reasoning_gym.licences import ALLOWED_LICENCES, _load, is_allowlisted, licence_of, sources_of  # noqa: E402

# OpenEuroLLM's target-language list as written in its notes (post-training-hub
# `configs/target-languages.yaml` is the source); copied here only to show the difference.
PROJECT_LANGUAGES = (
    "bg bs ca cs da de el es et eu fi fr ga gl hr hu is it lt lv mk mt nl no pl pt ro sk sl sq sr sv tr uk en"
).split()

# Allowed values that the signature and docstring do not spell out as data.
ALLOWED = {
    "min_level": "1, 2, 3, 4",
    "licence_scope": ", ".join(f'`"{x}"`' for x in LICENCE_SCOPES),
    "answer_instruction": ", ".join(f'`"{x}"`' for x in ANSWER_INSTRUCTIONS) + ", `None`",
    "language_reward_scope": '`"answer"`, `"full"`, `None`',
    "system_prompt": 'any string, `None`, `""`; legacy `"auto"`, `"en"`, `"none"`',
}


def cell(x) -> str:
    return str(x).replace("|", "\\|").replace("\n", " ")


def table(header, rows) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]
    return out


def names(xs) -> str:
    return ", ".join(f"`{x}`" for x in xs)


def licences_section() -> list[str]:
    sources, tasks = _load()
    out = ["#### Licence scopes", ""]
    out.append(f"Allow-list (`ALLOWED_LICENCES`): {', '.join(f'`{x}`' for x in sorted(ALLOWED_LICENCES))}.")
    out.append("")
    by_lic = defaultdict(list)
    for t in sorted(tasks):
        by_lic[licence_of(t)].append(t)
    rows = []
    for lic in sorted(by_lic, key=lambda x: (x not in ALLOWED_LICENCES, x)):
        rows.append((f"`{lic}`", "yes" if lic in ALLOWED_LICENCES else "no", len(by_lic[lic]), names(by_lic[lic])))
    out += table(["Licence of the task", "Allow-listed", "Tasks", "Task names"], rows)
    out += ["", f"{len(tasks)} tasks have an entry in `licences.yaml`.", ""]
    out += table(
        ["Source", "Licence", "What"],
        [(f"`{n}`", f"`{s['licence']}`", s["what"]) for n, s in sources.items()],
    )
    out += ["", "#### Default task set", ""]
    default = default_tasks()
    out.append(f"`tasks=None` gives {len(default)} of {len(DATASETS)} registered tasks: {names(default)}.")
    out.append("")
    rows = []
    for t in sorted(DATASETS):
        if t in default:
            continue
        why = []
        if not (TEMPLATES_DIR / t / "en.yaml").is_file():
            why.append("no English template (not converted)")
        if t in NON_DETERMINISTIC_TASKS:
            why.append("not deterministic: same seed, different output")
        if t in HASH_SEED_TASKS:
            why.append("needs a fixed PYTHONHASHSEED")
        if t in BENCHMARK_EVAL_TASKS:
            why.append("loads a public benchmark's evaluation split by default")
        if not is_allowlisted(t):
            bad = ", ".join(f"{n}: {lic}" for n, lic in sources_of(t) if lic not in ALLOWED_LICENCES)
            why.append(f"not allow-listed ({bad})")
        rows.append((f"`{t}`", "; ".join(why)))
    out += table(["Not in the default set", "Why"], rows)
    return out


def languages_section() -> list[str]:
    langs = sorted(RELEASE_LANGUAGES - BANNED)
    out = ["#### Languages", ""]
    out.append(f'`languages="all"` gives {len(langs)} codes (`RELEASE_LANGUAGES`): {names(langs)}.')
    out.append("")
    only_repo = sorted(set(langs) - set(PROJECT_LANGUAGES))
    only_proj = sorted(set(PROJECT_LANGUAGES) - set(langs))
    out.append(
        f"OpenEuroLLM list: {len(PROJECT_LANGUAGES)} codes. In this repo only: {names(only_repo)}. "
        f"In the OpenEuroLLM list only: {names(only_proj)}."
    )
    out.append("")
    out.append(
        'Aliases (`ALIASES`; accepted when asked for by name, not part of `"all"`; rows keep the asked code in '
        "`info.lang` and the code whose wording they use in `info.wording_lang`): "
        + ", ".join(f"`{a}` -> `{t}`" for a, t in sorted(ALIASES.items()))
        + "."
    )
    out.append("")
    en_only = [l for l in langs if l != "en" and file_level(SYSTEM_TASK, l) < 2]
    # Same function the environment uses, to be sure the list matches it.
    assert all(answer_instruction_for(l, 2)[1] == "en" for l in en_only)
    out.append(
        f"English answer-format instruction at `min_level=2` (no system-prompt file at level 2 or above): {names(en_only)}."
    )
    out.append("")
    task_dirs = sorted(
        p.name for p in TEMPLATES_DIR.iterdir() if p.is_dir() and p.name != SYSTEM_TASK and (p / "en.yaml").is_file()
    )
    counts = {l: Counter() for l in langs}
    reviewed = Counter()
    for t in task_dirs:
        for l in langs:
            f = TEMPLATES_DIR / t / f"{l}.yaml"
            if not f.is_file():
                continue
            meta = yaml.safe_load(f.read_text(encoding="utf-8")).get("_meta") or {}
            counts[l][level(meta)] += 1
            if l != "en" and (meta.get("reviewed_by") or "").startswith("human:"):
                reviewed[l] += 1
    rows = []
    for l in langs:
        c = counts[l]
        rows.append((f"`{l}`", c[1], c[2], c[3], c[4], sum(c.values()), reviewed[l]))
    total = Counter()
    for l in langs:
        total.update(counts[l])
    rows.append(("all", total[1], total[2], total[3], total[4], sum(total.values()), sum(reviewed.values())))
    out.append(
        f"Template files per wording level, over {len(task_dirs)} converted tasks (`{SYSTEM_TASK}` not counted). "
        "Levels: 1 flagged or not checked; 2 passed a model check by the drafting model; "
        "3 passed a model check by another model family; 4 reviewed by a human, or upstream English. "
        "`Human-reviewed` counts non-English files whose `_meta.reviewed_by` starts with `human:`."
    )
    out.append("")
    out += table(["Language", "Level 1", "Level 2", "Level 3", "Level 4", "Files", "Human-reviewed"], rows)
    n_rev = sum(reviewed.values())
    out += [
        "",
        f"Non-English wording is unreviewed by native speakers unless `_meta.reviewed_by` says otherwise "
        f"(files that do: {n_rev}).",
    ]
    return out


def docstring_args(doc: str) -> dict[str, str]:
    lines = doc.split("\n")
    start = next(i for i, l in enumerate(lines) if l.strip() == "Args:") + 1
    out, cur = {}, None
    for l in lines[start:]:
        m = re.match(r"^ {4}(\*\*)?(\w+): (.*)$", l)
        if m:
            cur = m.group(2)
            out[cur] = m.group(3).strip()
        elif cur and l.strip():
            out[cur] += " " + l.strip()
    return out


def metrics() -> list[tuple[str, str]]:
    """(name, docstring) of every `rubric.add_metric(fn, ...)` in load_environment, read from the source."""
    tree = ast.parse(inspect.getsource(load_environment).replace("\r\n", "\n"))
    fn = tree.body[0]
    nested = {n.name: n for n in ast.walk(fn) if isinstance(n, ast.FunctionDef) and n is not fn}
    out = []
    for call in ast.walk(fn):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "add_metric":
            a = call.args[0]
            if isinstance(a, ast.Name) and a.id in nested:
                doc = ast.get_docstring(nested[a.id]) or ""
                out.append((a.id, " ".join(doc.split())))
            elif isinstance(a, ast.Attribute):
                out.append((a.attr, "from `language_reward` (only when `language_reward_weight` > 0)"))
    return sorted(out, key=lambda x: x[0])


def args_section() -> list[str]:
    sig = inspect.signature(load_environment)
    docs = docstring_args(inspect.getdoc(load_environment))
    rows = []
    for name, p in sig.parameters.items():
        if p.kind is p.VAR_KEYWORD:
            rows.append((f"`**{name}`", "", "", docs.get(name, "")))
            continue
        ann = str(p.annotation).replace("typing.", "").replace("<class '", "").replace("'>", "")
        rows.append((f"`{name}`", f"`{p.default!r}`", ALLOWED.get(name, f"`{ann}`"), docs.get(name, "")))
    out = ["#### `load_environment` arguments", ""]
    out += table(["Name", "Default", "Allowed values / type", "Meaning"], rows)
    out += ["", "#### Metrics", ""]
    out.append("The reward is `task_reward`; these metrics are added to the rubric next to it.")
    out.append("")
    out += table(["Metric", "Meaning"], [(f"`{n}`", d) for n, d in metrics()])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--section", default="all", choices=["all", "licences", "languages", "args"])
    ap.add_argument("--seed", type=int, default=42, help="unused; the output is deterministic")
    a = ap.parse_args()
    parts = {"licences": licences_section, "languages": languages_section, "args": args_section}
    todo = list(parts) if a.section == "all" else [a.section]
    text = "\n\n".join("\n".join(parts[s]()) for s in todo) + "\n"
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    sys.stdout.write(text)
    print(f"\nsha256={hashlib.sha256(text.encode('utf-8')).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
