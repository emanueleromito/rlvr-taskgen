"""Multilingual Reasoning Gym tasks as a `verifiers` environment for prime-rl.

Recommended: export the rows once (`rlvr_tools/export_jsonl.py`), then point the env at them.
Combined config (`rl.toml`):

    [[orchestrator.train.env]]
    id = "rlvr-taskgen-env"
    name = "rlvr_multi"

    [orchestrator.train.env.args]
    dataset_path = "/path/to/export"     # directory with rows.jsonl + manifest.json
    reasoning_model = true

In a split orchestrator config the same block is `[[train.env]]` + `[train.env.args]`.
Without `dataset_path` the rows are generated in-process from `tasks`, `languages`, `n`, `seed`.

The reward is the task's own `score_answer` on the text inside the last `<answer>...</answer>`
of the final answer (after `</think>`). By default it is binary: 1.0 only for a full score.
Zero-weight metrics: `raw_score` (scorer value), `score_error` (scorer raised on the model's
answer), `item_error` (the item could not be regenerated: an infrastructure fault).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from reasoning_gym.factory import create_dataset
from reasoning_gym.utils import extract_answer

from .export import read_export
from .rows import LICENCE_SCOPES, build_rows, entry_for, prompt_parts, resolve_prompt_args, score_entry, select

__all__ = ["final_answer", "load_environment"]

logger = logging.getLogger("rlvr_taskgen_env")

# Keys this env writes into the rollout state for its zero-weight metrics.
RAW_SCORE_KEY = "rlvr_raw_score"
SCORE_ERROR_KEY = "rlvr_score_error"
ITEM_ERROR_KEY = "rlvr_item_error"


def _get(m: Any, key: str) -> Any:
    return m.get(key) if isinstance(m, dict) else getattr(m, key, None)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(_get(p, "text") or "") for p in content)
    return ""


def _last_assistant(completion: Any) -> Any:
    if isinstance(completion, str):
        return {"role": "assistant", "content": completion}
    msgs = [m for m in completion or [] if _get(m, "role") == "assistant"]
    return msgs[-1] if msgs else None


def final_answer(completion: Any, reasoning_model: bool = True, state: Optional[dict] = None) -> Optional[str]:
    """The answer part of the last assistant message, or None when there is no usable answer.

    Mirrors prime-rl's `is_unterminated`: None if `state["is_truncated"]`, or if `reasoning_model`
    and the message has no closed reasoning (no `reasoning_content` and no `</think>` in content).
    The answer is the content after the last `</think>`; when the parser already split the
    reasoning into `reasoning_content`, the content is the answer. `reasoning_model=False`: the
    content as is.
    """
    if state is not None and state.get("is_truncated"):
        return None
    msg = _last_assistant(completion)
    if msg is None:
        return None
    content = _text(_get(msg, "content"))
    if not reasoning_model:
        return content.strip()
    if not _get(msg, "reasoning_content") and "</think>" not in content:
        return None
    return content.split("</think>")[-1].strip()


def _full_text(completion: Any) -> str:
    """Reasoning plus content of the last assistant message (for language_reward_scope="full")."""
    msg = _last_assistant(completion)
    if msg is None:
        return ""
    content = _text(_get(msg, "content"))
    reasoning = _get(msg, "reasoning_content")
    return f"{reasoning}\n{content}" if reasoning else content


def _language_reward(weight: float, scope: Optional[str]):
    """(module or None, resolved scope). Raises when weight > 0 and the package or model is missing."""
    try:
        import language_reward as lr  # LumiOpen prime-rl: envs/language_reward
    except ImportError as e:
        if weight > 0:
            raise RuntimeError(
                f"language_reward_weight={weight} needs the `language_reward` package (prime-rl envs/language_reward)"
            ) from e
        if scope not in (None, "answer", "full"):
            raise ValueError(f"language_reward_scope must be 'answer' or 'full', got {scope!r}")
        return None, scope or "answer"
    return lr, lr.resolve_language_reward(weight, scope)  # raises if weight > 0 and the fastText model is missing


def _check_task_configs(task_configs: Optional[dict], seed: int) -> None:
    """Build every configured task once (size 1) so a bad config fails at load, not mid-run."""
    for task, cfg in (task_configs or {}).items():
        if not isinstance(cfg, dict):
            raise ValueError(f"task_configs['{task}'] must be a dict, got {type(cfg).__name__}")
        create_dataset(task, seed=seed, size=1, **cfg)[0]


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
    dataset_name: Optional[str] = None,
    num_train_examples: int = -1,
    verify_manifest: bool = True,
    system_prompt: Optional[str] = None,
    answer_instruction: Optional[str] = None,
    licence_scope: str = "allowlisted",
    reasoning_model: bool = True,
    binary_reward: bool = True,
    language_reward_weight: float = 0.0,
    language_reward_scope: Optional[str] = None,
    **kwargs,
) -> "vf.Environment":
    """Build the environment. All configuration errors raise here, not during the run.

    Args:
        tasks: task names, comma string, or None/"all" for the default set (converted,
            deterministic, licence-allowlisted; see `rows.default_tasks`).
        languages: language codes, comma string, or None/"all" for all release languages. `no` is an
            alias of `nb` (same items; rows carry `info.lang="no"`, `info.wording_lang="nb"`); asking
            for both raises. "all" does not include `no`.
        n: items per (task, language). Item `idx` is the same problem in every language.
        seed: item `idx` is generated from `Random(seed + idx)`, as upstream.
        min_level: wording level to include (1 flagged, 2/3 passed a model check, 4 human/upstream).
        task_configs: per-task config overrides (difficulty), e.g. {"basic_arithmetic": {"max_terms": 4}}.
        num_eval_examples: items per (task, language) for eval, generated in-process; 0 or less = none.
        eval_seed: seed for eval items; default `seed + 10_000_000`, so it does not overlap training.
        dataset_path: an export from `export_jsonl.py` (its directory or `rows.jsonl`). When set, the
            training rows come from it and keep the prompts they were exported with; tasks, languages,
            n, seed, min_level, task_configs, system_prompt and answer_instruction then only shape
            the eval set.
        dataset_name: alias of `dataset_path` (prime-rl envs use this name).
        num_train_examples: keep only the first k training rows (rows are shuffled); -1 = all.
        verify_manifest: check an export against its `manifest.json` (SHA-256, package version, git
            commit, one regenerated item per group). False skips this, for files you trust.
        system_prompt: None or "" = no system message (default); any other string = that text,
            verbatim, for every row. Legacy: "auto" = the instruction as system message in the row
            language, "en" = the same in English, "none" = no system message and no instruction.
        answer_instruction: where Reasoning Gym's answer-format instruction (`<answer>` tags) goes:
            "user" (default) = after the question, separated by a blank line; "system" = as the
            system message; "none" = nowhere. In the row language when its file is at `min_level`.
        licence_scope: "allowlisted" (default) = only tasks whose sources all have a licence in
            `reasoning_gym.licences.ALLOWED_LICENCES`; "all" = any task. Also applied to exports.
        reasoning_model: when True, an answer without closed reasoning scores 0 (as prime-rl's envs).
        binary_reward: True (default) = 1.0 only when the scorer gives 1.0, else 0.0. False = the
            scorer's raw value. The raw value is always reported as the `raw_score` metric.
        language_reward_weight: > 0 scales the reward by LumiOpen's `language_reward` check
            (needs that package and its fastText model). 0 = off.
        language_reward_scope: "answer" (default) or "full" (reasoning included), as in `language_reward`.
        **kwargs: forwarded to `vf.SingleTurnEnv`.
    """
    import verifiers as vf  # imported here so `rows` and the export script work without verifiers
    from datasets import Dataset

    if dataset_name is not None:
        if dataset_path is not None and dataset_path != dataset_name:
            raise ValueError("dataset_path and dataset_name are aliases; pass only one")
        dataset_path = dataset_name
    if licence_scope not in LICENCE_SCOPES:
        raise ValueError(f"licence_scope must be one of {LICENCE_SCOPES}, got {licence_scope!r}")
    if not isinstance(num_train_examples, int) or num_train_examples < -1 or num_train_examples == 0:
        raise ValueError(f"num_train_examples must be -1 (all) or a positive int, got {num_train_examples!r}")
    resolve_prompt_args(system_prompt, answer_instruction)
    lang_reward, language_reward_scope = _language_reward(language_reward_weight, language_reward_scope)

    gen = dict(
        tasks=tasks,
        languages=languages,
        seed=seed,
        min_level=min_level,
        task_configs=task_configs,
        system_prompt=system_prompt,
        answer_instruction=answer_instruction,
        licence_scope=licence_scope,
    )
    if dataset_path:
        rows = read_export(dataset_path, verify=verify_manifest, licence_scope=licence_scope)
        if not rows:
            raise ValueError(f"{dataset_path} has no rows")
    else:
        rows = None
    if rows is None or num_eval_examples > 0:
        if not select(tasks, languages, min_level, licence_scope):
            raise ValueError("no (task, language) pair has wording at min_level for these arguments")
        _check_task_configs(task_configs, seed)

    def build_dataset() -> Dataset:
        if rows is not None:
            out = []
            for r in rows:
                info = json.loads(r["info"]) if isinstance(r["info"], str) else r["info"]
                prompt = r.get("prompt")
                if prompt is None:  # jsonl from an older export has no prompt column
                    prompt = prompt_parts(r["question"], info["lang"], system_prompt, answer_instruction, min_level)[0]
                out.append({"prompt": prompt, "question": r["question"], "answer": r["answer"], "info": info})
        else:
            out = build_rows(n=n, **gen)
        if num_train_examples != -1:
            out = out[:num_train_examples]
        return Dataset.from_list(out)

    def build_eval_dataset() -> Dataset:
        es = seed + 10_000_000 if eval_seed is None else eval_seed
        return Dataset.from_list(build_rows(n=num_eval_examples, **{**gen, "seed": es}))

    def task_reward(completion, info, state=None, prompt=None, **_) -> float:
        if isinstance(info, str):
            info = json.loads(info)
        text = final_answer(completion, reasoning_model, state)
        raw, error, item_err = 0.0, 0.0, 0.0
        where = (info.get("task"), info.get("lang"), info.get("seed"), info.get("idx"))
        try:
            entry = entry_for(info)  # cached: the rollouts of one example regenerate it once
        except Exception:
            # Our fault, not the model's (bad row, other package version, missing data file):
            # it must show up as an infrastructure error, not as a low quality score.
            item_err, entry = 1.0, None
            logger.error("item regeneration failed (reward 0): task=%s lang=%s seed=%s idx=%s", *where, exc_info=True)
        if text is not None and entry is not None:
            try:
                raw = score_entry(extract_answer(text), info, entry)
            except Exception as e:
                # Some upstream scorers raise on a malformed answer (e.g. prime_factorization on
                # non-integers), so this is common during RL: one warning line, traceback at DEBUG.
                error = 1.0
                logger.warning("score failed (reward 0): task=%s lang=%s seed=%s idx=%s: %r", *where, e)
                logger.debug("score traceback", exc_info=True)
        if state is not None:
            state[RAW_SCORE_KEY] = raw
            state[SCORE_ERROR_KEY] = error
            state[ITEM_ERROR_KEY] = item_err
        if text is None or entry is None:
            return 0.0
        value = (1.0 if raw >= 1.0 else 0.0) if binary_reward else raw
        if lang_reward is None:
            return value
        question = _text(_get(prompt[-1], "content")) if prompt else ""
        scored = lang_reward.select_text(language_reward_scope, text, _full_text(completion))
        return lang_reward.apply_language_reward(value, question, scored, language_reward_weight, state)

    def raw_score(state=None, **_) -> float:
        """The task scorer's value before `binary_reward` (0 when there was no answer)."""
        return float((state or {}).get(RAW_SCORE_KEY, 0.0))

    def score_error(state=None, **_) -> float:
        """1.0 when the task's scorer raised on the model's answer (the reward was then 0)."""
        return float((state or {}).get(SCORE_ERROR_KEY, 0.0))

    def item_error(state=None, **_) -> float:
        """1.0 when the item could not be regenerated from the row's `info` (an infrastructure
        fault, logged at ERROR; the reward was then 0). Should always be 0."""
        return float((state or {}).get(ITEM_ERROR_KEY, 0.0))

    rubric = vf.Rubric(funcs=[task_reward])
    rubric.add_metric(raw_score, weight=0.0)
    rubric.add_metric(score_error, weight=0.0)
    rubric.add_metric(item_error, weight=0.0)
    if lang_reward is not None:
        rubric.add_metric(lang_reward.language_score)

    return vf.SingleTurnEnv(
        dataset=build_dataset,
        eval_dataset=build_eval_dataset if num_eval_examples > 0 else None,
        system_prompt=None,  # each row's `prompt` already holds its own system message, if any
        rubric=rubric,
        **kwargs,
    )
