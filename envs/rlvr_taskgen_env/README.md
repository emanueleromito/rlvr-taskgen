# rlvr-taskgen-env

A [verifiers](https://github.com/PrimeIntellect-ai/verifiers) environment for prime-rl. It serves the
multilingual tasks of the [rlvr-taskgen](../../README.md) fork (import package `reasoning_gym`) and
scores each answer with the task's own `score_answer`. No judge model is involved.

## Install

`rlvr-taskgen` is not on PyPI. Install it first from the repo root (or a built wheel), then this package:

```
pip install .
pip install ./envs/rlvr_taskgen_env
```

This package needs Python 3.12 or newer, `verifiers>=0.2.1` and `datasets>=3.3.0`.

## Config

```toml
[[orchestrator.train.env]]
id = "rlvr-taskgen-env"
name = "rlvr_multi"

[orchestrator.train.env.args]
dataset_path = "/path/to/export"   # directory written by rlvr_tools/export_jsonl.py
reasoning_model = true
binary_reward = true
language_reward_weight = 0.0
```

In a split orchestrator config the same block is `[[train.env]]` + `[train.env.args]`.

## Export

The recommended path is to freeze the rows once and load them:

```
python rlvr_tools/export_jsonl.py --languages it,de --n 100 --seed 42 --out /path/to/export
```

This writes `rows.jsonl` and `manifest.json` and prints the SHA-256 of `rows.jsonl`. Without
`dataset_path`, rows are generated in-process from `tasks`, `languages`, `n` and `seed`.

Always on load: every task in the file must be known, deterministic and inside `licence_scope`.
With `verify_manifest=true` (the default) the loader also needs `manifest.json` next to the rows and
checks: the SHA-256 and row count of `rows.jsonl`; the package version; the git commit (when both
sides know it); `PYTHONHASHSEED` for the hash-seed tasks; and one regenerated item per
(task, language, seed, size, config) group, compared with its row. Scoring regenerates each item
from `info`, so a file is only valid with the code that wrote it. `verify_manifest=false` skips
these checks; use it only for trusted files.

## Prompt shape

By default each row is a single user message: the question, a blank line, then the answer-format
instruction (Reasoning Gym's `<answer>` instruction) in the row's language. When the language has no
instruction file at `min_level`, the instruction is the upstream English text. `system_prompt=None`
or `""` means no system message. `answer_instruction="system"` moves the instruction to a system
message; `"none"` drops it.

## Reward

The reward is read from the text inside the last `<answer>...</answer>` of the final answer, that
is, after `</think>`. With `reasoning_model=true`, a reply with truncated or unterminated reasoning
scores 0. The reward is binary by default (1.0 only for a full score); `binary_reward=false` gives
the scorer's raw value. If the scorer raises on a malformed answer, the reward is 0 and the
`score_error` metric is 1. If the item cannot be regenerated from the row's `info` (bad row, other
package version, missing data file), the reward is 0 and the `item_error` metric is 1; it should
always be 0.

Number answers: when the score is below 1, the gold answer is a plain number and the answer is a
number written with a typographic minus (e.g. U+2212) or with no-break/thin-space digit grouping
(U+00A0, U+202F, U+2009), the scorer runs once more on the normalised number and the higher score
counts (also as `raw_score`). Decimal comma vs point is not changed. Details:
[docs/LIMITS.md](../../docs/LIMITS.md).

## Notes

- Five tasks have an empty gold answer in the rows (`boxnet`, `graph_color`, `propositional_logic`,
  `rush_hour`, `rubiks_cube`): the scorer checks the model's answer against the puzzle, not against a
  stored string. See [docs/LIMITS.md](../../docs/LIMITS.md) for which of them have a tested correct answer.
- `polynomial_multiplication` gives different items in different Python processes unless
  `PYTHONHASHSEED` is fixed. It is outside the default set; when it is requested, set the same
  `PYTHONHASHSEED` in the process that exports and in the trainer. Four other tasks that had this
  problem now pin their string hashes and need nothing (see `docs/LIMITS.md`).
- `codeio` is not deterministic and cannot be used.
- `languages` accepts `no` as an alias of `nb`: the same items, with `info.lang="no"` and
  `info.wording_lang="nb"`. `"all"` does not include it; asking for `no` and `nb` together raises.
- `language_reward_weight > 0` needs the `language_reward` package from LumiOpen's prime-rl
  (`envs/language_reward`) and its fastText model. It is untested here.
- Task and licence tables: [docs/REFERENCE.md](../../docs/REFERENCE.md). Overview: [root README](../../README.md).

## Arguments and metrics

All `load_environment` arguments (name, default, allowed values, meaning) and the metrics
(`raw_score`, `score_error`, `item_error`, and `language_score` with the language reward) are in
[docs/REFERENCE.md](../../docs/REFERENCE.md). Limits: [docs/LIMITS.md](../../docs/LIMITS.md).
