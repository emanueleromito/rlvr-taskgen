"""Language-gap eval: the same held-out problems in every language, scored by the task's own checker.

Item `idx` is the same problem in every language, so a drop from English is the language's cost.
Items come from `seed + 10_000_000` (the env's eval seed), so they never overlap training rows.

    # GPU (vLLM); the model must be pinned
    python experiments/multilingual-rl/code/eval_lang_gap.py --model Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
    # CPU self-check: answers with the gold answer, every score must be 1
    python experiments/multilingual-rl/code/eval_lang_gap.py --backend gold --n 3 --languages en,it

Writes `completions.jsonl` (one line per item) and `summary.json` (accuracy per task x language,
per language, and the gap to English) under `--out`, and prints the SHA-256 of both. Strict scores need the
`<answer>` tag (what the RL reward sees); lenient scores fall back to the last `\\boxed{}`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "envs" / "rlvr_taskgen_env"))

from rlvr_taskgen_env import final_answer  # noqa: E402
from rlvr_taskgen_env.rows import build_rows, score  # noqa: E402

from reasoning_gym.utils import extract_answer  # noqa: E402

EVAL_OFFSET = 10_000_000  # same as the env's default eval_seed
# Wording checked (level >= 2) in at least 34 of 36 languages; arithmetic, number theory,
# algebra, time, grids, strings. Chosen before any model was run.
DEFAULT_TASKS = [
    "chain_sum",
    "products",
    "gcd",
    "prime_factorization",
    "fraction_simplification",
    "simple_equations",
    "time_intervals",
    "maze",
    "spiral_matrix",
    "isomorphic_strings",
]
# Not used in training, same coverage rule, also chosen before any model was run on them.
HELD_OUT_TASKS = [
    "lcm",
    "count_primes",
    "number_filtering",
    "polynomial_multiplication",
    "advanced_geometry",
    "binary_matrix",
    "rotate_matrix",
    "largest_island",
    "palindrome_generation",
    "string_insertion",
]
# fastText labels that count as the same language (it cannot tell these apart reliably)
LID_GROUPS = [{"nb", "nn", "no"}, {"bs", "hr", "sr", "sh"}]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def same_language(predicted: str, lang: str) -> bool:
    if predicted == lang:
        return True
    return any(predicted in g and lang in g for g in LID_GROUPS)


GEN_KEYS = ("model", "seed", "thinking", "temperature", "top_p", "top_k", "max_tokens", "max_model_len")


def generate_vllm(rows: list[dict], a, out: Path) -> tuple[list[str], list[int]]:
    """Generate one task at a time and save each to `out/generations/<task>.json`.

    A rerun with the same settings reuses saved tasks, so a stopped job resumes instead of starting over.
    """
    gen_dir = out / "generations"
    gen_dir.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["info"]["task"]].append(i)
    texts, ntoks = [None] * len(rows), [None] * len(rows)
    llm = sp = None
    for task, idxs in groups.items():
        prompts = [rows[i]["prompt"] for i in idxs]
        key = hashlib.sha256(
            json.dumps([{k: getattr(a, k) for k in GEN_KEYS}, prompts], ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        f = gen_dir / f"{task}.json"
        saved = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        if saved.get("key") != key:
            if llm is None:
                from vllm import LLM, SamplingParams

                name, _, rev = a.model.partition("@")
                llm = LLM(model=name, revision=rev or None, seed=a.seed, max_model_len=a.max_model_len)
                sp = SamplingParams(
                    temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, max_tokens=a.max_tokens, seed=a.seed
                )
            outs = llm.chat(prompts, sp, chat_template_kwargs={"enable_thinking": a.thinking})
            saved = {
                "key": key,
                "texts": [o.outputs[0].text for o in outs],
                "tokens": [len(o.outputs[0].token_ids) for o in outs],
            }
            f.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
            print(f"generated {task}: {len(idxs)} items", flush=True)
        else:
            print(f"reused {task}: {len(idxs)} items", flush=True)
        for j, i in enumerate(idxs):
            texts[i], ntoks[i] = saved["texts"][j], saved["tokens"][j]
    return texts, ntoks


def generate_gold(rows: list[dict]) -> list[str]:
    return [f"<answer>{r['answer']}</answer>" for r in rows]


def lid_model(path: str | None):
    if not path:
        return None
    import fasttext

    model = fasttext.load_model(path)
    assert lid(model, "Questa è una frase in italiano.") == "it"  # fail before any GPU work
    return model


def lid(model, text: str) -> str | None:
    text = " ".join(text.split())
    if model is None or not text:
        return None
    # model.f.predict: FastText.predict breaks under NumPy 2 (np.array(..., copy=False))
    ((_, label),) = model.f.predict(text, 1, 0.0, "strict")
    return label.replace("__label__", "")


def last_boxed(text: str | None) -> str | None:
    """Content of the last \\boxed{...} (nested braces allowed), or None."""
    if not text:
        return None
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth = start + len("\\boxed{"), 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j].strip()
    return None


def _per_lang_and_gap(cell: dict, tasks: list[str], langs: list[str]) -> tuple[dict, dict]:
    # per-language mean over the tasks that language has, and the English mean over the same tasks
    per_lang, gap = {}, {}
    for lang in langs:
        ts = [t for t in tasks if (t, lang) in cell]
        per_lang[lang] = round(mean(mean(cell[(t, lang)]) for t in ts), 4)
        en_ts = [t for t in ts if (t, "en") in cell]
        if lang != "en" and en_ts:
            gap[lang] = round(
                mean(mean(cell[(t, lang)]) for t in en_ts) - mean(mean(cell[(t, "en")]) for t in en_ts), 4
            )
    return per_lang, gap


BARE_CHARS = 20  # fewer non-space characters than this outside the answer = no visible reasoning


def reasoning_chars(final: str | None, extracted: str | None) -> int:
    """Non-space characters outside the <answer> block (or outside the bare answer)."""
    text = final or ""
    if extracted is not None:
        text = re.sub(r"<answer>.*?</answer>", " ", text, flags=re.S)
    return len("".join(text.split()))


def summarize(records: list[dict]) -> dict:
    reason = defaultdict(list)
    ntok = defaultdict(list)
    trunc = defaultdict(list)
    think_ok = defaultdict(list)
    cell = defaultdict(list)
    cell_len = defaultdict(list)
    lid_ok = defaultdict(list)
    fmt = defaultdict(list)
    level = {}
    sys_lang = {}
    for r in records:
        key = (r["task"], r["lang"])
        cell[key].append(r["score"])
        cell_len[key].append(r.get("score_lenient", r["score"]))
        if "reasoning_chars" in r:
            reason[r["lang"]].append(r["reasoning_chars"])
        if r.get("output_tokens") is not None:
            ntok[r["lang"]].append(r["output_tokens"])
        if r.get("think_lid") is not None:
            think_ok[r["lang"]].append(same_language(r["think_lid"], r["lang"]))
        if "truncated" in r:
            trunc[r["lang"]].append(r["truncated"])
        fmt[r["lang"]].append(r["extracted"] is not None)
        level[key] = r["level"]
        sys_lang[r["lang"]] = r["system_prompt_lang"]
        if r["lid"] is not None:
            lid_ok[r["lang"]].append(same_language(r["lid"], r["lang"]))
    tasks = sorted({t for t, _ in cell})
    langs = sorted({lang for _, lang in cell})
    by_cell = {f"{t}/{lang}": round(mean(cell[(t, lang)]), 4) for t, lang in sorted(cell)}
    per_lang, gap = _per_lang_and_gap(cell, tasks, langs)
    per_lang_l, gap_l = _per_lang_and_gap(cell_len, tasks, langs)
    return {
        "items": len(records),
        "tasks": tasks,
        "accuracy_per_language": per_lang,
        "gap_to_english": gap,
        # lenient: falls back to the last \boxed{} when there is no <answer> tag
        "accuracy_per_language_lenient": per_lang_l,
        "gap_to_english_lenient": gap_l,
        "answer_tag_rate": {lang: round(mean(v), 4) for lang, v in sorted(fmt.items())},
        # share of answers with (almost) no visible reasoning, and the median reasoning length
        "bare_answer_rate": {lang: round(mean(c < BARE_CHARS for c in v), 4) for lang, v in sorted(reason.items())},
        "median_reasoning_chars": {lang: median(v) for lang, v in sorted(reason.items())},
        "truncated_rate": {lang: round(mean(v), 4) for lang, v in sorted(trunc.items())},
        "median_output_tokens": {lang: median(v) for lang, v in sorted(ntok.items())},
        "total_output_tokens": sum(sum(v) for v in ntok.values()),
        "answer_language_match": {lang: round(mean(v), 4) for lang, v in sorted(lid_ok.items())},
        "think_language_match": {lang: round(mean(v), 4) for lang, v in sorted(think_ok.items())},
        "system_prompt_lang": dict(sorted(sys_lang.items())),
        "accuracy_per_cell": by_cell,
        "accuracy_per_cell_lenient": {
            f"{t}/{lang}": round(mean(cell_len[(t, lang)]), 4) for t, lang in sorted(cell_len)
        },
        "level_per_cell": {f"{t}/{lang}": lv for (t, lang), lv in sorted(level.items())},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="<hf-repo>@<commit sha> (pinned) or a local model dir; needed for --backend vllm")
    ap.add_argument("--backend", choices=["vllm", "gold"], default="vllm")
    ap.add_argument("--tasks", default=",".join(DEFAULT_TASKS), help="comma list, or `heldout` for HELD_OUT_TASKS")
    ap.add_argument("--languages", default="all")
    ap.add_argument("--n", type=int, default=50, help="items per (task, language)")
    ap.add_argument("--seed", type=int, default=42, help="items use seed + 10_000_000")
    ap.add_argument("--min-level", type=int, default=2)
    ap.add_argument("--system-prompt", default="auto", help="auto, en or none")
    ap.add_argument("--thinking", action="store_true", help="Qwen3 thinking mode (much longer outputs)")
    ap.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="0 = greedy; for --thinking Qwen recommends 0.6 with --top-p 0.95 --top-k 20",
    )
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=-1)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--lid", help="path to fastText lid.176.bin (CC BY-SA 3.0); off when not given")
    ap.add_argument("--out", default=str(ROOT / "_local" / "out" / "eval"))
    a = ap.parse_args(argv)
    if a.backend == "vllm" and (not a.model or ("@" not in a.model and not Path(a.model).is_dir())):
        ap.error("--model must be <hf-repo>@<commit sha> or a local model dir (e.g. a trained checkpoint)")

    if a.tasks == "heldout":
        a.tasks = ",".join(HELD_OUT_TASKS)
    sp = None if a.system_prompt == "none" else a.system_prompt
    rows = build_rows(
        a.tasks, a.languages, n=a.n, seed=a.seed + EVAL_OFFSET, min_level=a.min_level, shuffle=False, system_prompt=sp
    )
    lm = lid_model(a.lid)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.backend == "gold":
        texts, ntoks = generate_gold(rows), [None] * len(rows)
    else:
        texts, ntoks = generate_vllm(rows, a, out)  # saved per task, so a crash loses no GPU work

    records = []
    for r, text, ntok in zip(rows, texts, ntoks):
        info = r["info"]
        final = final_answer(text, reasoning_model=a.thinking)
        extracted = extract_answer(final) if final is not None else None
        outside = final.replace(extracted, " ") if final and extracted else (final or "")
        lenient = extracted if extracted is not None else last_boxed(final)
        strict = score(extracted, info) if extracted is not None else 0.0
        records.append(
            {
                "task": info["task"],
                "lang": info["lang"],
                "idx": info["idx"],
                "level": info["level"],
                "system_prompt_lang": info["system_prompt_lang"],
                "completion": text,
                "extracted": extracted,
                "score": strict,
                "extracted_lenient": lenient,
                # counted on the whole completion, so <think> content counts as reasoning
                "reasoning_chars": reasoning_chars(text, extracted),
                "output_tokens": ntok,
                "truncated": final is None,
                "score_lenient": strict if extracted is not None else (score(lenient, info) if lenient else 0.0),
                # language of the visible text around the answer (task answers are often just numbers)
                "lid": lid(lm, outside.replace("<answer>", " ").replace("</answer>", " ")),
                "think_lid": lid(lm, " ".join(re.findall(r"<think>(.*?)(?:</think>|$)", text, flags=re.S))),
            }
        )

    comp = out / "completions.jsonl"
    with open(comp, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {"args": {k: v for k, v in vars(a).items() if k != "out"}, **summarize(records)}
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
