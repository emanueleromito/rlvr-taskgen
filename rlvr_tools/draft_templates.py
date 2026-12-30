#!/usr/bin/env python3
"""Draft a task's template file in another language with a model served through OpenRouter.

Reads reasoning_gym/i18n/templates/<task>/en.yaml, asks the model for the same keys in
<lang>, checks the result against English (same keys, same list lengths and order, same
{placeholders}: T1, T2), and writes <lang>.yaml with _meta.reviewed_by: null (unreviewed).
The request and the raw response are saved under _local/out/drafts/ for the record.

The drafting model must pass the provenance rules first (T11; I18N.md). The default is
the one chosen in the plan: Mistral Large 3 (2512, Apache-2.0), served by Mistral only
(no fallbacks). Until 2026-12-15 it was Mistral Medium 3.5 (switched for cost).

API key: env OPENROUTER_API_KEY, else --key-file <json> with --key-path (dotted), e.g.
  --key-file ~/.local/share/opencode/auth.json --key-path openrouter.key
The key is never printed or written.

Usage: <python> rlvr_tools/draft_templates.py --task basic_arithmetic --lang it [--force] [--dry-run]
Prints the SHA-256 of the written file.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rlvr_tools"))
from check_templates import BANNED_DRAFTERS, compare  # noqa: E402

from reasoning_gym.i18n.languages import BANNED, RELEASE_LANGUAGES  # noqa: E402

TEMPLATES = ROOT / "reasoning_gym" / "i18n" / "templates"
OUT = ROOT / "_local" / "out" / "drafts"
URL = "https://openrouter.ai/api/v1/chat/completions"

# Pinned identity of the default model (HF repo and commit read 2026-12-15).
DEFAULT_MODEL = "mistralai/mistral-large-2512"
DEFAULT_HF = "mistralai/Mistral-Large-3-675B-Instruct-2512@51330c9da67945183568346369a07be224e5e1b0"
DEFAULT_PROVIDER = "Mistral"

NAMES = {
    "bg": "Bulgarian",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "et": "Estonian",
    "fi": "Finnish",
    "fr": "French",
    "ga": "Irish",
    "hr": "Croatian",
    "hu": "Hungarian",
    "it": "Italian",
    "lv": "Latvian",
    "lt": "Lithuanian",
    "mt": "Maltese",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "sk": "Slovak",
    "sl": "Slovenian",
    "es": "Spanish",
    "sv": "Swedish",
    "ca": "Catalan",
    "eu": "Basque",
    "gl": "Galician",
    "bs": "Bosnian",
    "mk": "Macedonian",
    "sq": "Albanian",
    "sr": "Serbian",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "is": "Icelandic",
    "nb": "Norwegian Bokmål",
    "nn": "Norwegian Nynorsk",
}

PROMPT = """You are localising the wording of math exercise prompts from English into {name}.

Below is a JSON object of English strings. Return a JSON object with exactly the same keys
and structure, where every string is rewritten in natural, idiomatic {name} as a native
teacher would phrase an exercise.

Rules:
- Keep every placeholder in curly braces (like {{expression}}) exactly as it is, untranslated.
- Lists must keep the same number of items in the same order; item i must mean item i.
- Keep different items different (they are alternative phrasings).
- Keep any tags such as <answer> unchanged.
- Use {name} punctuation conventions.
- Return only the JSON object, nothing else.

English:
{english}
"""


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
    p.add_argument("--lang", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--hf", default=DEFAULT_HF, help="hf-repo@sha recorded in _meta")
    p.add_argument("--provider", default=DEFAULT_PROVIDER)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--key-file")
    p.add_argument("--key-path", default="openrouter.key")
    p.add_argument("--force", action="store_true", help="overwrite an existing file")
    p.add_argument("--dry-run", action="store_true", help="print the prompt, send nothing")
    a = p.parse_args()

    if a.lang in BANNED or a.lang not in RELEASE_LANGUAGES or a.lang == "en":
        sys.exit(f"language '{a.lang}' not allowed here")
    for b in BANNED_DRAFTERS:
        if b in (a.model + a.hf).lower():
            sys.exit(f"drafter '{b}' is never allowed (T11)")
    en_file = TEMPLATES / a.task / "en.yaml"
    target = TEMPLATES / a.task / f"{a.lang}.yaml"
    if target.exists() and not a.force:
        sys.exit(f"{target.relative_to(ROOT)} exists (use --force)")

    en = yaml.safe_load(en_file.read_text(encoding="utf-8"))
    body_en = {k: v for k, v in en.items() if k != "_meta"}
    prompt = PROMPT.format(name=NAMES[a.lang], english=json.dumps(body_en, ensure_ascii=False, indent=2))
    request = {
        "model": a.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": a.seed,
        "max_tokens": 2000,
        "response_format": {"type": "json_object"},
        "provider": {"order": [a.provider], "allow_fallbacks": False},
    }
    if a.dry_run:
        print(prompt)
        return 0

    req = urllib.request.Request(
        URL,
        data=json.dumps(request).encode(),
        headers={
            "Authorization": "Bearer " + load_key(a),
            "Content-Type": "application/json",
            "X-Title": "rlvr-taskgen",
        },
    )
    resp = json.load(urllib.request.urlopen(req, timeout=180))
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    OUT.mkdir(parents=True, exist_ok=True)
    record = OUT / f"{a.task}.{a.lang}.{stamp}.json"
    record.write_text(
        json.dumps({"request": request, "response": resp}, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    text = resp["choices"][0]["message"]["content"].strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    draft = json.loads(text)
    errs: list[str] = []
    warns: list[str] = []
    compare(body_en, draft, a.lang, errs, warns, a.lang)
    print(
        f"served: model={resp.get('model')} provider={resp.get('provider')} "
        f"tokens={resp.get('usage', {}).get('total_tokens')} cost={resp.get('usage', {}).get('cost')}"
    )
    for w in warns:
        print("WARN ", w)
    if errs:
        for e in errs:
            print("ERROR", e)
        print(f"not written; raw response in {record.relative_to(ROOT)}")
        return 1

    meta = {
        "drafted_by": f"model:{a.hf} via openrouter/{resp.get('provider')} {dt.date.today().isoformat()}",
        "reviewed_by": None,
        "notes": (
            f"Draft, unreviewed. Requested model {a.model}, temperature 0, seed {a.seed}; "
            f"served model {resp.get('model')}; response id {resp.get('id')}; "
            f"prompt in rlvr_tools/draft_templates.py."
        ),
    }
    out = yaml.safe_dump({"_meta": meta, **draft}, allow_unicode=True, sort_keys=False, width=100)
    target.write_text(out, encoding="utf-8", newline="\n")
    print(f"wrote {target.relative_to(ROOT)}")
    print("sha256", hashlib.sha256(out.encode("utf-8")).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
