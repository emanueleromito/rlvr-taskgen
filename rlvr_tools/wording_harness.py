#!/usr/bin/env python3
"""Wording harness: draft, check and repair a task's template files in many languages.

Per task and language (full description in WORDING.md):
  1. draft      the model rewrites en.yaml in the target language (prompt from draft_templates.py)
  2. structure  local checks: same keys, list lengths, {placeholders}; list items distinct;
                not identical to English (T1, T2, T9)
  3. back       the judge model translates the draft back to English, in a fresh context
  4. judge      the judge model compares English / draft / back-translation per string, in a fresh
                context, and flags meaning changes or unnatural wording
  5. repair     flagged strings are re-drafted with the judge's reason; back to 2 (max --rounds)
  6. write      <lang>.yaml with reviewed_by: null and model_checked: pass | flagged

The judge model (steps 3-4) defaults to the drafting model. --judge-model gives a model from
another family, which breaks the same-model circle (see WORDING.md for the checked one).

A model check is not a review. reviewed_by stays null until a human reads the file.
Files with reviewed_by set are never touched.

Every model call is cached by the SHA-256 of its request (_local/out/llm_cache/) and logged
with its cost (_local/out/llm_ledger.jsonl): a re-run with the same inputs makes no calls.
Per-language reports: _local/out/wording/<task>/<lang>.json.

Usage:
  <python> rlvr_tools/wording_harness.py --task basic_arithmetic [--langs sl,de | --all]
         [--rounds 2] [--workers 6] [--key-file ~/.local/share/opencode/auth.json]
         [--judge-model qwen/qwen3-235b-a22b-2507 --judge-hf <repo>@<sha> --judge-provider deepinfra/fp8]
Prints a summary table and its SHA-256.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rlvr_tools"))
from check_templates import BANNED_DRAFTERS, compare, near_duplicates  # noqa: E402
from draft_templates import DEFAULT_HF, DEFAULT_MODEL, DEFAULT_PROVIDER, NAMES  # noqa: E402
from draft_templates import PROMPT as DRAFT_PROMPT  # noqa: E402

from reasoning_gym.i18n.languages import BANNED, RELEASE_LANGUAGES  # noqa: E402
from reasoning_gym.i18n.plural import CATEGORIES, REQUIRED, PluralStr, has_plural  # noqa: E402

VERSION = "wording_harness v2.4"
TEMPLATES = ROOT / "reasoning_gym" / "i18n" / "templates"
STYLE = ROOT / "rlvr_tools" / "wording_style"  # optional <lang>.md style notes, added to prompts
TASKS = ROOT / "rlvr_tools" / "wording_tasks"  # optional <task>.yaml: notes + sample values
OUT = ROOT / "_local" / "out"
CACHE = OUT / "llm_cache"
LEDGER = OUT / "llm_ledger.jsonl"
URL = "https://openrouter.ai/api/v1/chat/completions"
RETRY_CODES = {429, 500, 502, 503, 504}


def _urlopen_retry(req, tries=6, wait=10.0):
    """POST with backoff on rate limits and server errors (10, 20, 40, 80, 160 s; Retry-After wins)."""
    import time

    for attempt in range(tries):
        try:
            return json.load(urllib.request.urlopen(req, timeout=180))
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_CODES or attempt == tries - 1:
                raise
            ra = e.headers.get("Retry-After") if e.headers else None
            time.sleep(float(ra) if ra and ra.isdigit() else wait * 2**attempt)


_ledger_lock = threading.Lock()

BACK_PROMPT = """Translate each {name} string below into English, as literally as possible while
staying grammatical. Keep placeholders in curly braces unchanged. Return a JSON object with the
same keys, nothing else.

{strings}
"""

JUDGE_PROMPT = """You are checking {name} wording for task prompts given to a solver.
{context}
For each key you get the English source, the {name} draft, a back-translation of the draft
into English made independently, and (if present) examples: the draft with real values put in
place of the placeholders.

For each key decide:
- ok = true only if the {name} draft gives the student the same instruction as the English
  source (same task, nothing added or lost) AND reads as natural {name} a teacher would write.
- ok = false otherwise, with a reason in English: quote the problem word or phrase and say
  what is wrong with it (wrong meaning, unnatural, wrong register, ...).
If notes about this task are given above, text the notes ask for is required, not an addition:
do not flag it as added. The notes never allow leaving out anything the English source says.
Before calling something added or lost, read the English source again and quote it.
Check the examples too: the sentence must be grammatical with the value in place (case
endings, articles, agreement). Strings in the same list are alternative phrasings of one
instruction; that is fine.

Return a JSON object: {{"<key>": {{"ok": true|false, "reason": "..."}}, ...}}, nothing else.

{items}
"""

PLURAL_NOTE = """
Plural forms: where a count placeholder needs a noun or verb that changes with the number
(e.g. English "{{n}} queen(s)", "{{n}} litres"), write an ICU plural block instead of a
fixed form: {{n, plural, one {{# word}} other {{# words}}}}. `#` stands for the number;
other placeholders may appear inside a branch; blocks do not nest; no `=0` keys.
{name} categories: {cats}; every block must give {req}. Use a block only where the
grammar needs it; a string without one is fine.
"""

REPAIR_PROMPT = """You are fixing {name} wording for task prompts given to a solver.
{context}
For each key: the English source, the current {name} draft, and the problem a reviewer found.
Write a corrected {name} string that gives the same instruction as the English, in natural
{name}. Keep placeholders in curly braces exactly as they are.
{plural}{style}
Return a JSON object mapping each key to the corrected string only:
{{"<key>": "<corrected {name} string>", ...}}, nothing else.

{items}
"""


# --- template helpers -------------------------------------------------------------------------


def flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def set_path(obj, path, value):
    parts = re.findall(r"[^.\[\]]+|\[\d+\]", path)
    for p in parts[:-1]:
        obj = obj[int(p[1:-1])] if p.startswith("[") else obj[p]
    last = parts[-1]
    if last.startswith("["):
        obj[int(last[1:-1])] = value
    else:
        obj[last] = value


def structure_issues(en: dict, draft: dict, lang: str | None = None) -> dict[str, str]:
    """Return {path: reason} for local failures; '' key for whole-object errors."""
    errs: list[str] = []
    warns: list[str] = []
    compare(en, draft, "", errs, warns, lang)
    issues: dict[str, str] = {}
    for e in errs + [w for w in warns if "identical to English" in w]:
        path, _, reason = e.partition(": ")
        issues[path.lstrip("/").replace("/", ".")] = reason
    if errs:
        return issues
    for key, val in draft.items():
        if isinstance(val, list):
            en_dups = near_duplicates(en.get(key) or [])
            for i, j in near_duplicates(val).items():
                if i not in en_dups:
                    issues[f"{key}[{i}]"] = (
                        f"same as item [{j}] apart from case/punctuation/spacing "
                        "(alternatives must differ in wording)"
                    )
    return issues


def load_task_cfg(task: str) -> dict:
    f = TASKS / f"{task}.yaml"
    return (yaml.safe_load(f.read_text(encoding="utf-8")) or {}) if f.exists() else {}


def _fmt(template: str, lang: str | None, **values) -> str:
    """str.format, resolving plural blocks first when the string has any."""
    return (PluralStr(template, lang) if lang and has_plural(template) else template).format(**values)


def resolve_sample(sample: dict, strings: dict, lang: str | None = None) -> dict:
    """A sample value {ref: <key>, args: {...}} is rendered from the draft's own key, so a slot
    filled by another template (e.g. base_conversion source_binary) shows the language's
    own wording, not the English sample value. Plain values pass through."""
    out = {}
    for k, v in sample.items():
        if isinstance(v, dict) and "ref" in v:
            out[k] = _fmt(strings[v["ref"]], lang, **(v.get("args") or {}))
        else:
            out[k] = v
    return out


def render_examples(
    template: str, samples: list[dict], strings: dict | None = None, lang: str | None = None
) -> list[str]:
    out = []
    for s in samples:
        try:
            out.append(_fmt(template, lang, **resolve_sample(s, strings or {}, lang)))
        except (KeyError, IndexError, ValueError, TypeError):
            pass
    return out


# --- model calls ------------------------------------------------------------------------------


class Client:
    def __init__(self, key: str, model: str, provider: str):
        self.key, self.model, self.provider = key, model, provider

    def ask_json(self, prompt: str, seed: int, temperature: float = 0.0, tag: str = "") -> tuple[dict, dict]:
        request = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "seed": seed,
            "max_tokens": 4000,
            "response_format": {"type": "json_object"},
            "provider": {"order": [self.provider], "allow_fallbacks": False},
        }
        h = hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        cached = CACHE / f"{h}.json"
        if cached.exists():
            resp = json.loads(cached.read_text(encoding="utf-8"))["response"]
            hit = True
        else:
            req = urllib.request.Request(
                URL,
                data=json.dumps(request).encode(),
                headers={
                    "Authorization": "Bearer " + self.key,
                    "Content-Type": "application/json",
                    "X-Title": "rlvr-taskgen",
                },
            )
            resp = _urlopen_retry(req)
            CACHE.mkdir(parents=True, exist_ok=True)
            cached.write_text(
                json.dumps({"request": request, "response": resp}, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            hit = False
        usage = resp.get("usage") or {}
        with _ledger_lock:
            with LEDGER.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "time": dt.datetime.now(dt.timezone.utc).isoformat(),
                            "tag": tag,
                            "request_sha256": h,
                            "cache_hit": hit,
                            "model": resp.get("model"),
                            "provider": resp.get("provider"),
                            "tokens": usage.get("total_tokens"),
                            "cost": 0 if hit else usage.get("cost"),
                        }
                    )
                    + "\n"
                )
        text = resp["choices"][0]["message"]["content"].strip()
        if text.startswith("```"):
            text = text.strip("`").removeprefix("json").strip()
        info = {
            "request_sha256": h,
            "cache_hit": hit,
            "served_model": resp.get("model"),
            "provider": resp.get("provider"),
            "cost": 0 if hit else usage.get("cost") or 0,
        }
        return json.loads(text), info


# --- the loop ---------------------------------------------------------------------------------


def run_language(client: Client, a, task: str, lang: str, en_body: dict, judge: Client | None = None) -> dict:
    judge = judge or client
    name = NAMES[lang]
    style_file = STYLE / f"{lang}.md"
    style = style_file.read_text(encoding="utf-8").strip() if style_file.exists() else ""
    style_block = f"\nStyle notes for {name}:\n{style}\n" if style else ""
    plural_block = (
        PLURAL_NOTE.format(name=name, cats=", ".join(CATEGORIES[lang]), req=", ".join(REQUIRED[lang]))
        if lang in CATEGORIES
        else ""
    )
    task_cfg = load_task_cfg(task)
    context = f"About this task: {task_cfg['notes'].strip()}\n" if task_cfg.get("notes") else ""
    samples = task_cfg.get("samples") or []
    today = dt.date.today().isoformat()
    target = TEMPLATES / task / f"{lang}.yaml"
    old_meta = (yaml.safe_load(target.read_text(encoding="utf-8")) or {}).get("_meta") or {} if target.exists() else {}
    history = list(old_meta.get("history") or [])  # only grows; see WORDING.md
    repairs: list[dict] = []
    en_flat = dict(flatten(en_body))
    report = {
        "task": task,
        "lang": lang,
        "harness": VERSION,
        "model": a.model,
        "provider": a.provider,
        "judge_model": judge.model,
        "judge_provider": judge.provider,
        "style_notes": str(style_file.relative_to(ROOT)) if style else None,
        "task_notes": bool(context),
        "samples": len(samples),
        "steps": [],
    }
    cost = 0.0

    def call(prompt, step, seed=a.seed, who=None):
        nonlocal cost
        out, info = (who or client).ask_json(prompt, seed=seed, tag=f"{task}/{lang}/{step}")
        cost += info["cost"]
        report["steps"].append({"step": step, **info})
        return out

    draft_prompt = DRAFT_PROMPT.format(name=name, english=json.dumps(en_body, ensure_ascii=False, indent=2))
    if context or style or plural_block:
        draft_prompt = draft_prompt.replace("\nEnglish:\n", f"\n{context}{plural_block}{style_block}\nEnglish:\n")
    draft = call(draft_prompt, "draft")
    first_draft = json.loads(json.dumps(draft))
    flags: dict[str, str] = {}
    to_check = list(en_flat)  # paths still to back-translate and judge
    for rnd in range(a.rounds + 1):
        issues = structure_issues(en_body, draft, lang)
        if "" in issues or any(p not in en_flat for p in issues):
            report.update(status="error", error=f"structure: {issues}", cost=cost)
            return report
        flags = dict(issues)
        sem_paths = [p for p in to_check if p not in issues]
        if sem_paths:
            d_flat = dict(flatten(draft))
            back = call(
                BACK_PROMPT.format(
                    name=name, strings=json.dumps({p: d_flat[p] for p in sem_paths}, ensure_ascii=False, indent=2)
                ),
                f"back{rnd}",
                who=judge,
            )
            items = {}
            for p in sem_paths:
                items[p] = {"english": en_flat[p], name: d_flat[p], "back_translation": back.get(p, "")}
                ex = render_examples(d_flat[p], samples, d_flat, lang)
                if ex:
                    items[p]["examples"] = ex
            verdict = call(
                JUDGE_PROMPT.format(name=name, context=context, items=json.dumps(items, ensure_ascii=False, indent=2)),
                f"judge{rnd}",
                who=judge,
            )
            for p in sem_paths:
                v = verdict.get(p) or {}
                if v.get("ok") is not True:
                    flags[p] = v.get("reason") or "judge gave no verdict"
            report["steps"][-1]["verdict"] = verdict
            report["steps"][-2]["back"] = back
        # keep earlier flags for paths not re-checked this round
        for p, r in report.get("open_flags", {}).items():
            if p not in to_check and p not in flags:
                flags[p] = r
        report["open_flags"] = flags
        if not flags or rnd == a.rounds:
            break
        d_flat = dict(flatten(draft))
        items = {p: {"english": en_flat[p], "draft": d_flat[p], "problem": r} for p, r in flags.items()}
        fixed = call(
            REPAIR_PROMPT.format(
                name=name,
                context=context,
                style=style_block,
                plural=plural_block,
                items=json.dumps(items, ensure_ascii=False, indent=2),
            ),
            f"repair{rnd}",
        )
        report["steps"][-1]["fixed"] = fixed
        report["steps"][-1]["before"] = {p: d_flat[p] for p in flags}
        for p in flags:
            new = fixed.get(p)
            if isinstance(new, dict):  # models sometimes echo the item with a "corrected" field
                new = new.get("corrected")
            if isinstance(new, str) and new != d_flat[p]:
                set_path(draft, p, new)
                repairs.append(
                    {
                        "event": "repair",
                        "date": today,
                        "round": rnd + 1,
                        "path": p,
                        "from": d_flat[p],
                        "to": new,
                        "reason": flags[p],
                    }
                )
        to_check = list(flags)
        report["open_flags"] = {}

    status = "pass" if not flags else "flagged"
    d_flat, f_flat = dict(flatten(draft)), dict(flatten(first_draft))
    report.update(
        status=status,
        flags=flags,
        cost=cost,
        draft=draft,
        changed_by_repair=sorted(p for p in d_flat if d_flat[p] != f_flat.get(p)),
    )
    report.pop("open_flags", None)

    writing = [s for s in report["steps"] if s["step"] == "draft" or s["step"].startswith("repair")]
    checking = [s for s in report["steps"] if s not in writing]
    served = {s["served_model"] for s in writing}
    providers = {s["provider"] for s in writing}
    judged_by = (
        f"model:{a.judge_hf or a.hf} via openrouter/"
        f"{'/'.join(sorted(map(str, {s['provider'] for s in checking}))) or judge.provider}"
    )
    drafted_by = f"model:{a.hf} via openrouter/{'/'.join(sorted(map(str, providers)))} {today}"
    history.append({"event": "draft", "date": today, "by": drafted_by, "harness": VERSION})
    history += repairs
    history.append(
        {
            "event": "model_check",
            "date": today,
            "harness": VERSION,
            "by": judged_by,
            "result": status,
            "open_flags": len(flags),
        }
    )
    meta = {
        "drafted_by": drafted_by,
        "reviewed_by": None,
        "model_checked": status,
        "model_flags": flags or None,
        "notes": (
            f"Unreviewed. {VERSION} (see WORDING.md): draft, back-translation, judge, "
            f"up to {a.rounds} repair rounds; temperature 0, seed {a.seed}; served model "
            f"{', '.join(sorted(map(str, served)))}; judge {judged_by}; repaired: {', '.join(report['changed_by_repair']) or 'none'}."
        ),
        "history": history,
    }
    hard: list[str] = []
    compare(en_body, draft, "", hard, [], lang)
    if hard:  # wrong keys/placeholders crash the task or change it (T1, T2): never write such a file
        report.update(
            status="flagged",
            written=False,
            flags={**flags, **{e.partition(": ")[0].lstrip("/").replace("/", "."): e.partition(": ")[2] for e in hard}},
        )
        return report
    out = yaml.safe_dump({"_meta": meta, **draft}, allow_unicode=True, sort_keys=False, width=100)
    target.write_text(out, encoding="utf-8", newline="\n")
    smoke = smoke_test(task, lang)
    if smoke:  # e.g. a plural block on a word slot: structure is fine, rendering crashes
        target.unlink()
        report.update(status="flagged", written=False, flags={**flags, "smoke": smoke})
        return report
    report["file_sha256"] = hashlib.sha256(out.encode("utf-8")).hexdigest()
    return report


def smoke_test(task: str, lang: str, n: int = 20) -> str | None:
    """Generate n items with the new file and score each gold answer; the error text, or None."""
    import reasoning_gym
    from reasoning_gym.factory import DATASETS
    from reasoning_gym.i18n import _read, load_templates

    _read.cache_clear()  # the file was just (re)written
    if task not in DATASETS:  # system_prompt: no generator; the file must load
        try:
            load_templates(task, lang)
        except Exception as e:
            return f"{type(e).__name__}: {e}"
        return None
    try:
        ds = reasoning_gym.create_dataset(task, language=lang, size=n, seed=42)
        for i in range(n):
            item = ds[i]
            if item["answer"] is not None and ds.score_answer(item["answer"], item) != 1.0:
                return f"item {i}: gold answer does not score 1.0"
    except Exception as e:  # any crash means the file must not be used
        return f"{type(e).__name__}: {e}"
    return None


def load_key(a) -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key
    if not a.key_file:
        sys.exit("no OPENROUTER_API_KEY and no --key-file")
    data = json.loads(Path(a.key_file).expanduser().read_text(encoding="utf-8"))
    for part in a.key_path.split("."):
        data = data[part]
    return data


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--langs", help="comma-separated codes")
    g.add_argument("--all", action="store_true", help="every release language except en")
    p.add_argument("--rounds", type=int, default=2, help="max repair rounds")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--hf", default=DEFAULT_HF)
    p.add_argument("--provider", default=DEFAULT_PROVIDER)
    p.add_argument("--judge-model", help="OpenRouter id for back-translation and judge (default: --model)")
    p.add_argument("--judge-hf", help="<hf-repo>@<sha> of the judge, recorded in _meta")
    p.add_argument("--judge-provider", help="provider for the judge, no fallbacks (default: --provider)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--key-file")
    p.add_argument("--key-path", default="openrouter.key")
    a = p.parse_args()

    if a.judge_model and not (a.judge_hf and a.judge_provider):
        sys.exit("--judge-model needs --judge-hf <repo>@<sha> and --judge-provider")
    for b in BANNED_DRAFTERS:
        if b in (a.model + a.hf + (a.judge_model or "") + (a.judge_hf or "")).lower():
            sys.exit(f"model '{b}' is never allowed (T11)")
    langs = sorted(RELEASE_LANGUAGES - BANNED - {"en"}) if a.all else a.langs.split(",")
    for lang in langs:
        if lang in BANNED or lang not in RELEASE_LANGUAGES or lang == "en":
            sys.exit(f"language '{lang}' not allowed here")
    task_dir = TEMPLATES / a.task
    en = yaml.safe_load((task_dir / "en.yaml").read_text(encoding="utf-8"))
    en_body = {k: v for k, v in en.items() if k != "_meta"}

    todo, skipped = [], []
    for lang in langs:
        f = task_dir / f"{lang}.yaml"
        if f.exists() and (yaml.safe_load(f.read_text(encoding="utf-8")).get("_meta") or {}).get("reviewed_by"):
            skipped.append(lang)
        else:
            todo.append(lang)

    key = load_key(a)
    client = Client(key, a.model, a.provider)
    judge = Client(key, a.judge_model, a.judge_provider) if a.judge_model else client
    rep_dir = OUT / "wording" / a.task
    rep_dir.mkdir(parents=True, exist_ok=True)

    def one(lang):
        try:
            r = run_language(client, a, a.task, lang, en_body, judge)
        except (urllib.error.URLError, json.JSONDecodeError, KeyError, ValueError) as e:
            r = {"task": a.task, "lang": lang, "status": "error", "error": f"{type(e).__name__}: {e}", "cost": 0}
        (rep_dir / f"{lang}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        return r

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(one, todo))

    lines = [
        f"task={a.task} harness={VERSION} model={a.model} provider={a.provider} "
        f"judge={judge.model} judge_provider={judge.provider} rounds={a.rounds}",
        f"{'lang':5} {'status':8} {'repaired':>8} {'flags':>5}  first flag",
    ]
    for r in sorted(results, key=lambda r: r["lang"]):
        fl = r.get("flags") or {}
        first = next(iter(fl.items()), ("", ""))
        lines.append(
            f"{r['lang']:5} {r['status']:8} {len(r.get('changed_by_repair', [])):>8} {len(fl):>5}  "
            + (f"{first[0]}: {first[1]}" if fl else (r.get("error", "") if r["status"] == "error" else ""))
        )
    for lang in skipped:
        lines.append(f"{lang:5} {'skipped':8} {'':>8} {'':>5}  reviewed by a human; not touched")
    counts = {s: sum(r["status"] == s for r in results) for s in ("pass", "flagged", "error")}
    lines.append(
        f"languages={len(results)} pass={counts['pass']} flagged={counts['flagged']} "
        f"error={counts['error']} skipped={len(skipped)} new_cost_usd={sum(r.get('cost') or 0 for r in results):.6f}"
    )
    text = "\n".join(lines) + "\n"
    (rep_dir / "summary.txt").write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    print("sha256", hashlib.sha256(text.encode("utf-8")).hexdigest())
    return 0 if counts["error"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
