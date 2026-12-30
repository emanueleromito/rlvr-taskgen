"""GSM8K-X: the same maths word problems in English and 20 EU languages, as an outside benchmark.

Data (downloaded at run time, never committed):
  Eurolingua/gsm8kx @ 363d87617cd417b731dc860194a6935fd5ff49ae  (MIT; GSM8K test set machine-translated with DeepL)
  openai/gsm8k      @ 740312add88f781978c0658806c59bc2815b9866  (MIT; the English originals)
Row `i` is the same problem in every language. The first `--n` test problems are used.

The prompt is the system message of the RL tasks (in the row's language, same rule as the tasks) plus
the question; the answer is read from the `<answer>` tag and compared to the gold number after `####`.
Lenient scoring falls back to the last number in the reply.

    python experiments/multilingual-rl/code/eval_gsm8kx.py --backend gold --n 5 --data _local/gsm8kx
    python experiments/multilingual-rl/code/eval_gsm8kx.py --model /path/to/model --n 250 --data /vol/gsm8kx --out out/gsm8kx
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "envs" / "rlvr_taskgen_env"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_lang_gap import generate_vllm, sha256  # noqa: E402
from rlvr_taskgen_env import final_answer  # noqa: E402
from rlvr_taskgen_env.rows import prompt_for, system_prompt_for  # noqa: E402

from reasoning_gym.utils import extract_answer  # noqa: E402

X_REPO, X_REV = "Eurolingua/gsm8kx", "363d87617cd417b731dc860194a6935fd5ff49ae"
EN_REPO, EN_REV = "openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866"
EN_FILE = "main/test-00000-of-00001.parquet"
# file code -> release language
LANGS = {
    "BG": "bg",
    "CS": "cs",
    "DA": "da",
    "DE": "de",
    "EL": "el",
    "ES": "es",
    "ET": "et",
    "FI": "fi",
    "FR": "fr",
    "HU": "hu",
    "IT": "it",
    "LT": "lt",
    "LV": "lv",
    "NL": "nl",
    "PL": "pl",
    "PT-PT": "pt",
    "RO": "ro",
    "SK": "sk",
    "SL": "sl",
    "SV": "sv",
}
NUMBER = re.compile(r"-?\d[\d.,   ']*\d|-?\d")


def fetch(repo: str, rev: str, name: str, data: Path) -> Path:
    dest = data / repo.replace("/", "__") / rev / name
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(
            f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}", headers={"User-Agent": "rlvr-taskgen"}
        )
        with urllib.request.urlopen(req) as r:
            dest.write_bytes(r.read())
    return dest


def gold_number(answer: str) -> str:
    return answer.rsplit("####", 1)[1].strip().replace(",", "")


def to_number(text: str | None) -> float | None:
    """Read a number written with either `.` or `,` as decimal mark and any thousands separator."""
    if text is None:
        return None
    m = NUMBER.findall(text)
    if not m:
        return None
    s = re.sub(r"[   ']", "", m[-1])
    seps = [c for c in s if c in ".,"]
    if len(seps) == 1:
        head, tail = s.split(seps[0])
        # one separator followed by exactly three digits: thousands (1.000, 1,000); otherwise decimal
        s = head + tail if len(tail) == 3 and head.lstrip("-") not in ("", "0") else head + "." + tail
    elif seps:
        last = seps[-1]
        if seps.count(last) > 1:  # 1.000.000
            s = s.replace(".", "").replace(",", "")
        else:  # 1.234,5 or 1,234.5: the last separator is the decimal mark
            head, tail = s.rsplit(last, 1)
            s = head.replace(".", "").replace(",", "") + "." + tail
    try:
        return float(s)
    except ValueError:
        return None


def correct(answer: str | None, gold: str) -> float:
    got = to_number(answer)
    return float(got is not None and abs(got - float(gold)) < 1e-6)


def load(data: Path, n: int, langs: list[str]) -> list[dict]:
    rows = []
    per_lang = {}
    if "en" in langs:
        import pandas as pd

        df = pd.read_parquet(fetch(EN_REPO, EN_REV, EN_FILE, data))
        per_lang["en"] = [{"question": q, "answer": a} for q, a in zip(df["question"], df["answer"])][:n]
    for code, lang in LANGS.items():
        if lang in langs:
            lines = fetch(X_REPO, X_REV, f"gsm8k_{code}_test.jsonl", data).read_text(encoding="utf-8").splitlines()
            per_lang[lang] = [json.loads(x) for x in lines[:n]]
    for lang, items in per_lang.items():
        system, system_lang = system_prompt_for(lang, "auto")
        for i, it in enumerate(items):
            rows.append(
                {
                    "prompt": prompt_for(it["question"], system),
                    "gold": gold_number(it["answer"]),
                    # "task" groups the saved generations, one file per language
                    "info": {"task": lang, "lang": lang, "idx": i, "system_prompt_lang": system_lang},
                }
            )
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="<hf-repo>@<commit sha> or a local model dir")
    ap.add_argument("--backend", choices=["vllm", "gold"], default="vllm")
    ap.add_argument("--languages", default="all", help="all, or a comma list (en plus the 20 GSM8K-X languages)")
    ap.add_argument("--n", type=int, default=250, help="problems per language (the first n of the test set)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--data", default=str(ROOT / "_local" / "gsm8kx"), help="download directory")
    ap.add_argument("--out", default=str(ROOT / "_local" / "out" / "gsm8kx"))
    a = ap.parse_args(argv)
    a.thinking, a.temperature, a.top_p, a.top_k = False, 0.0, 1.0, -1  # greedy, as in eval_lang_gap.py
    all_langs = ["en", *LANGS.values()]
    langs = all_langs if a.languages == "all" else [x.strip() for x in a.languages.split(",") if x.strip()]
    if set(langs) - set(all_langs):
        ap.error(f"no GSM8K-X data for {sorted(set(langs) - set(all_langs))}")
    rows = load(Path(a.data), a.n, langs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.backend == "gold":
        texts, ntoks = [f"<answer>{r['gold']}</answer>" for r in rows], [None] * len(rows)
    else:
        if not a.model:
            ap.error("--model is needed for --backend vllm")
        texts, ntoks = generate_vllm(rows, a, out)

    records = []
    for r, text, ntok in zip(rows, texts, ntoks):
        final = final_answer(text, reasoning_model=False)
        extracted = extract_answer(final) if final is not None else None
        strict = correct(extracted, r["gold"]) if extracted is not None else 0.0
        records.append(
            {
                "task": "gsm8kx",
                "lang": r["info"]["lang"],
                "idx": r["info"]["idx"],
                "gold": r["gold"],
                "completion": text,
                "extracted": extracted,
                "score": strict,
                "score_lenient": strict if extracted is not None else correct(final, r["gold"]),
                "output_tokens": ntok,
                "truncated": final is None,
            }
        )
    comp = out / "completions.jsonl"
    with open(comp, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    by = defaultdict(list)
    for rec in records:
        by[rec["lang"]].append(rec)
    acc = {k: round(mean(x["score"] for x in v), 4) for k, v in sorted(by.items())}
    summary = {
        "args": {k: v for k, v in vars(a).items() if k not in ("out", "data")},
        "data": {X_REPO: X_REV, EN_REPO: EN_REV},
        "items": len(records),
        "accuracy_per_language": acc,
        "accuracy_per_language_lenient": {
            k: round(mean(x["score_lenient"] for x in v), 4) for k, v in sorted(by.items())
        },
        "gap_to_english": {k: round(v - acc["en"], 4) for k, v in acc.items() if k != "en"} if "en" in acc else {},
        "answer_tag_rate": {k: round(mean(x["extracted"] is not None for x in v), 4) for k, v in sorted(by.items())},
        "median_output_tokens": {
            k: median(x["output_tokens"] for x in v) for k, v in sorted(by.items()) if v[0]["output_tokens"] is not None
        },
    }
    summ = out / "summary.json"
    summ.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"items={len(records)} mean_accuracy={mean(x['score'] for x in records):.4f} "
        f"lenient={mean(x['score_lenient'] for x in records):.4f}"
    )
    print(f"completions_sha256={sha256(comp)}")
    print(f"summary_sha256={sha256(summ)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
