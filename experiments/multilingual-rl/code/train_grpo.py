"""GRPO on rlvr-taskgen tasks, with the same problems shown in different languages.

Every arm sees the same problems in the same order: item (task, idx) uses the same seed in every
language, and an arm only decides the language each item is shown in:

    en     English only
    multi  round-robin over the languages the task has (English is one of them, about 1 in 36)
    half   every other item in English, the rest round-robin over the task's other languages

So any difference between the arms comes from the language of the prompts, not from different or
more problems. `--seed` fixes the problems; `--train-seed` (default: `--seed`) is the sampling and
training seed, so several training seeds can share one problem set.

    # CPU check, no torch/trl needed: builds both arms, scores gold answers (all must be 1)
    python experiments/multilingual-rl/code/train_grpo.py --dry-run --n-items 4
    # GPU (Modal: experiments/multilingual-rl/code/modal_train.py)
    python experiments/multilingual-rl/code/train_grpo.py --model /path/to/snapshot --arm multi --out out/multi

Training items come from `--seed` (42); the eval uses `seed + 10_000_000`, so they never overlap.
The reward is the task's own `score_answer` on the `<answer>` tag (0 without the tag), as in the env,
plus `--format-reward` (0.1) when the reply has exactly one `<answer>...</answer>` and was not cut off:
a pre-trained-only model rarely uses the tag or stops (measured: 13% tag rate), so without it almost every
group scores 0 and GRPO gets no signal. With `--min-reasoning-chars N` a reply with fewer than N
non-space characters before the tag earns nothing, neither score nor bonus: otherwise a bare answer is
paid in full and the policy can drop its reasoning. `--mask-truncated` keeps replies cut off at the
length limit out of the loss (DAPO, arXiv 2503.14476), so long reasoning is not pushed down for being
cut. Every arm gets the same reward; the eval scores the task only.
Writes `train_rows.jsonl` (prompt order), `rewards.jsonl` (every reward with task and language),
`log_history.json` and the trained model under `--out`, and prints SHA-256s.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "envs" / "rlvr_taskgen_env"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_lang_gap import DEFAULT_TASKS, sha256  # noqa: E402
from rlvr_taskgen_env import final_answer  # noqa: E402
from rlvr_taskgen_env.rows import build_rows, score  # noqa: E402

from reasoning_gym.utils import extract_answer  # noqa: E402

ARMS = ("en", "multi", "half")


def arm_rows(arm: str, tasks: list[str], n: int, seed: int, min_level: int = 2) -> list[dict]:
    """Rows for one arm, in training order. Same (task, idx) list and order in every arm."""
    langs = "en" if arm == "en" else "all"
    rows = build_rows(tasks, langs, n=n, seed=seed, min_level=min_level, shuffle=False, system_prompt="auto")
    by_key = {(r["info"]["task"], r["info"]["idx"], r["info"]["lang"]): r for r in rows}
    task_langs = {t: sorted({lang for (tt, _, lang) in by_key if tt == t}) for t in tasks}
    keys = [(t, i) for t in tasks for i in range(n)]
    random.Random(seed).shuffle(keys)
    out = []
    for pos, (t, i) in enumerate(keys):
        ls = task_langs[t]
        if arm == "half":
            ls = ["en"] if pos % 2 == 0 else [x for x in ls if x != "en"]
        # round-robin per task over its languages, offset per task so languages spread over tasks
        lang = ls[(i + tasks.index(t)) % len(ls)]
        out.append(by_key[(t, i, lang)])
    return out


def completion_text(c) -> str:
    if isinstance(c, str):
        return c
    return "".join(m.get("content") or "" for m in c if m.get("role") == "assistant")


def reward_for(text: str, info: dict) -> float:
    final = final_answer(text, reasoning_model=False)
    extracted = extract_answer(final) if final is not None else None
    return score(extracted, info) if extracted is not None else 0.0


def format_ok(text: str, ids, max_len: int, min_reasoning_chars: int = 0) -> bool:
    """Exactly one <answer>...</answer>, generation stopped before the length limit, and at least
    `min_reasoning_chars` non-space characters before the tag."""
    return (
        text.count("<answer>") == 1
        and text.count("</answer>") == 1
        and text.index("<answer>") < text.index("</answer>")
        and (ids is None or len(ids) < max_len)
        and len("".join(text[: text.index("<answer>")].split())) >= min_reasoning_chars
    )


def reasoning_stats(text: str) -> tuple[int, float]:
    """Non-space characters before <answer>, and the share of distinct words there (low = repeated filler)."""
    words = text.split("<answer>")[0].split()
    return sum(len(w) for w in words), (len(set(words)) / len(words) if words else 0.0)


def make_reward_func(log_path: Path, format_reward: float = 0.0, max_len: int = 512, min_reasoning_chars: int = 0):
    """Task score plus a format bonus. With `min_reasoning_chars` > 0 neither is paid to a reply with less
    text than that before <answer>. The log keeps the ungated score next to what was paid."""
    log = open(log_path, "a", encoding="utf-8", newline="\n")
    calls = {"n": 0}

    def task_reward(prompts, completions, info_json, completion_ids=None, **_):
        calls["n"] += 1
        out = []
        ids_list = completion_ids or [None] * len(completions)
        for c, ij, ids in zip(completions, info_json, ids_list):
            info = json.loads(ij)
            text = completion_text(c)
            r = reward_for(text, info)
            fmt = format_ok(text, ids, max_len, min_reasoning_chars)
            chars, distinct = reasoning_stats(text)
            paid = (r if chars >= min_reasoning_chars else 0.0) + (format_reward if fmt else 0.0)
            out.append(paid)
            log.write(
                json.dumps(
                    {
                        "call": calls["n"],
                        "task": info["task"],
                        "lang": info["lang"],
                        "idx": info["idx"],
                        "reward": r,
                        "paid": paid,
                        "format": fmt,
                        "tokens": None if ids is None else len(ids),
                        "reasoning_chars": chars,
                        "reasoning_distinct": round(distinct, 3),
                    }
                )
                + "\n"
            )
        log.flush()
        return out

    return task_reward


def write_rows(rows: list[dict], path: Path) -> str:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(
                json.dumps(
                    {"prompt": r["prompt"], "answer": r["answer"], "info": r["info"]},
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
    return sha256(path)


def dry_run(a, tasks: list[str]) -> int:
    for arm in ARMS:
        rows = arm_rows(arm, tasks, a.n_items, a.seed)
        bad = [r["info"] for r in rows if reward_for(f"<answer>{r['answer']}</answer>", r["info"]) != 1.0]
        langs = Counter(r["info"]["lang"] for r in rows)
        keys = hashlib.sha256(json.dumps([(r["info"]["task"], r["info"]["idx"]) for r in rows]).encode()).hexdigest()
        print(
            f"{arm}: rows={len(rows)} langs={len(langs)} en={langs['en']} gold_not_1={len(bad)} problem_order_sha256={keys}"
        )
        if bad:
            print("  e.g.", bad[:3])
            return 1
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="local snapshot dir of a pinned model")
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    ap.add_argument("--n-items", type=int, default=240, help="training items per task")
    ap.add_argument("--seed", type=int, default=42, help="fixes the problems and their order")
    ap.add_argument("--train-seed", type=int, help="sampling and training seed (default: --seed)")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--format-reward", type=float, default=0.1)
    ap.add_argument(
        "--min-reasoning-chars",
        type=int,
        default=0,
        help="pay score and bonus only with this many non-space characters before <answer>",
    )
    ap.add_argument(
        "--mask-truncated", action="store_true", help="leave replies cut off at the length limit out of the loss"
    )
    ap.add_argument("--micro-batch", type=int, default=8, help="completions per forward pass")
    ap.add_argument("--max-completion-length", type=int, default=512)
    ap.add_argument("--vllm-gpu-memory", type=float, default=0.3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "_local" / "out" / "train"))
    a = ap.parse_args(argv)
    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    if a.dry_run:
        return dry_run(a, tasks)
    if not a.model or not a.arm:
        ap.error("--model and --arm are needed (or --dry-run)")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = arm_rows(a.arm, tasks, a.n_items, a.seed)
    print(
        f"train_rows_sha256={write_rows(rows, out / 'train_rows.jsonl')} rows={len(rows)} "
        f"langs={len({r['info']['lang'] for r in rows})}",
        flush=True,
    )

    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    completions_per_step = a.prompts_per_step * a.num_generations
    if completions_per_step % a.micro_batch:
        ap.error("prompts-per-step * num-generations must be a multiple of micro-batch")
    ds = Dataset.from_list([{"prompt": r["prompt"], "info_json": json.dumps(r["info"], sort_keys=True)} for r in rows])
    (out / "rewards.jsonl").unlink(missing_ok=True)
    cfg = GRPOConfig(
        output_dir=str(out / "ckpt"),
        seed=a.seed if a.train_seed is None else a.train_seed,
        max_steps=a.max_steps,
        learning_rate=a.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
        per_device_train_batch_size=a.micro_batch,
        gradient_accumulation_steps=completions_per_step // a.micro_batch,
        num_generations=a.num_generations,
        max_completion_length=a.max_completion_length,
        temperature=1.0,
        # TRL starts vLLM with a fixed seed, so the config seed alone does not change the samples
        generation_kwargs=None if a.train_seed is None else {"seed": a.train_seed},
        mask_truncated_completions=a.mask_truncated,
        shuffle_dataset=False,  # keep the shared problem order
        chat_template_kwargs={"enable_thinking": False},  # same prompt format as the eval
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=a.vllm_gpu_memory,
        vllm_max_model_length=4096,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=a.model,
        args=cfg,
        train_dataset=ds,
        reward_funcs=make_reward_func(
            out / "rewards.jsonl", a.format_reward, a.max_completion_length, a.min_reasoning_chars
        ),
    )
    trainer.train()
    model_dir = out / "model"
    trainer.save_model(str(model_dir))
    trainer.processing_class.save_pretrained(str(model_dir))
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1) + "\n", encoding="utf-8")
    print(f"rewards_sha256={sha256(out / 'rewards.jsonl')}")
    print(f"log_history_sha256={sha256(out / 'log_history.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
