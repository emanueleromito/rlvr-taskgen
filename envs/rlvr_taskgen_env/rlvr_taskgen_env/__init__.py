"""Multilingual Reasoning Gym tasks as a `verifiers` environment for prime-rl.

    [[orchestrator.train.env]]
    id = "rlvr-taskgen-env"
    name = "rlvr_it"
    ratio = 1.0
    args = { languages = ["it"], n = 200, seed = 42 }

Rows are generated in-process (no data file needed) or read from a jsonl written by
`rlvr_tools/export_jsonl.py`. The reward is the task's own `score_answer` on the text
inside the last `<answer>...</answer>` of the final answer (reasoning removed).
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from reasoning_gym.utils import extract_answer

from .rows import build_rows, prompt_for, score, system_prompt_for

__all__ = ["load_environment"]

_THINK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def _get(m: Any, key: str) -> Any:
    return m.get(key) if isinstance(m, dict) else getattr(m, key, None)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(_get(p, "text") or "") for p in content)
    return ""


def final_answer(completion: Any, reasoning_model: bool = True) -> Optional[str]:
    """Text of the last assistant message with `<think>` blocks removed; None if a block never closes."""
    if isinstance(completion, str):
        text = completion
    else:
        msgs = [m for m in completion or [] if _get(m, "role") == "assistant"]
        if not msgs:
            return None
        text = _text(_get(msgs[-1], "content"))
    text = _THINK.sub("", text)
    if reasoning_model and "<think>" in text:
        return None
    return text.strip()


def _read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [{"question": r["question"], "answer": r["answer"], "info": r["info"]} for r in rows]


def load_environment(
    tasks: Optional[list[str] | str] = None,
    languages: Optional[list[str] | str] = None,
    n: int = 100,
    seed: int = 42,
    min_level: int = 2,
    task_configs: Optional[dict[str, dict]] = None,
    num_eval_examples: int = 0,
    eval_seed: Optional[int] = None,
    dataset_path: Optional[str] = None,
    system_prompt: Optional[str] = "auto",
    reasoning_model: bool = True,
    language_reward_weight: float = 0.0,
    language_reward_scope: str = "answer",
    **kwargs,
) -> "vf.Environment":
    """Build the environment.

    Args:
        tasks: task names, comma string, or None/"all" for every converted task.
        languages: language codes, comma string, or None/"all" for all release languages.
        n: items per (task, language). Item `idx` is the same problem in every language.
        seed: item `idx` is generated from `Random(seed + idx)`, as upstream.
        min_level: wording level to include (1 flagged, 2/3 passed a model check, 4 human/upstream).
        task_configs: per-task config overrides (difficulty), e.g. {"basic_arithmetic": {"max_terms": 4}}.
        num_eval_examples: items per (task, language) for eval; 0 = no eval set.
        eval_seed: seed for eval items; default `seed + 10_000_000`, so it does not overlap training.
        dataset_path: jsonl from `export_jsonl.py`; when set, the generation arguments are ignored.
        system_prompt: "auto" (default) = the row language's translation of Reasoning Gym's system
            prompt when its file is at `min_level` or above, else the English one; "en" = always English;
            None = no system message; any other string = that text for every row. All ask for `<answer>` tags.
        reasoning_model: when True, an unclosed `<think>` block scores 0.
        language_reward_weight: > 0 scales the reward by LumiOpen's `language_reward` check
            (needs that package). 0 = off.
        language_reward_scope: "answer" or "full" (reasoning included), as in `language_reward`.
        **kwargs: forwarded to `vf.SingleTurnEnv`.
    """
    import verifiers as vf  # imported here so `rows` and the export script work without verifiers
    from datasets import Dataset

    gen = dict(tasks=tasks, languages=languages, seed=seed, min_level=min_level, task_configs=task_configs,
               system_prompt=system_prompt)

    def build_dataset() -> Dataset:
        rows = _read_jsonl(dataset_path) if dataset_path else build_rows(n=n, **gen)
        for r in rows:  # jsonl from an older export has no prompt column
            if "prompt" not in r:
                info = json.loads(r["info"]) if isinstance(r["info"], str) else r["info"]
                r["prompt"] = prompt_for(r["question"], system_prompt_for(info["lang"], system_prompt, min_level)[0])
        return Dataset.from_list(rows)

    def build_eval_dataset() -> Dataset:
        es = seed + 10_000_000 if eval_seed is None else eval_seed
        return Dataset.from_list(build_rows(n=num_eval_examples, **{**gen, "seed": es}))

    lang_reward = None
    if language_reward_weight > 0:
        import language_reward as lang_reward  # LumiOpen prime-rl: envs/language_reward

    def task_reward(completion, info, state=None, prompt=None, **_) -> float:
        text = final_answer(completion, reasoning_model)
        if text is None:
            return 0.0
        if isinstance(info, str):
            info = json.loads(info)
        value = score(extract_answer(text), info)
        if lang_reward is None:
            return value
        question = _text(_get(prompt[-1], "content")) if prompt else ""
        full = completion if isinstance(completion, str) else _text(
            _get([m for m in completion if _get(m, "role") == "assistant"][-1], "content")
        )
        scored = lang_reward.select_text(language_reward_scope, text, full)
        return lang_reward.apply_language_reward(value, question, scored, language_reward_weight, state)

    rubric = vf.Rubric(funcs=[task_reward])
    if lang_reward is not None:
        rubric.add_metric(lang_reward.language_score)

    return vf.SingleTurnEnv(
        dataset=build_dataset,
        eval_dataset=build_eval_dataset if num_eval_examples > 0 else None,
        system_prompt=None,  # each row's `prompt` already holds its own system message
        rubric=rubric,
        **kwargs,
    )
