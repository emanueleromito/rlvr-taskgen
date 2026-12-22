# Using this in OpenEuroLLM post-training

For the OpenEuroLLM post-training team: how rlvr-taskgen can be used in the RL stage of Prelude
post-training.

Statements about the OpenEuroLLM setup were read from public repos at one point in time (prime-rl,
LumiOpen fork, branch `prelude` @ `bd555379`; post-training-hub, branch `codex/prelude-reference-hub`
@ `a5308999`). They may have changed since; corrections are welcome.

## How to try it

1. **Install both packages into the Prime-RL environment.** `rlvr-taskgen` (import package
   `reasoning_gym`) and `rlvr-taskgen-env`, from a checkout or wheels; neither is on PyPI. Python 3.12
   or newer.
   **This is the open step.** No documented way to add a third-party environment was found in the
   OpenEuroLLM setup, so the right way to install it there is not known.
2. **Export rows once:**
   ```
   python rlvr_tools/export_jsonl.py --languages it,de --n 100 --seed 42 --out /path/to/export
   ```
   This writes `rows.jsonl` and `manifest.json`.
3. **Point the trainer at the export.** Combined config:
   ```toml
   [[orchestrator.train.env]]
   id = "rlvr-taskgen-env"
   name = "rlvr_multi"

   [orchestrator.train.env.args]
   dataset_path = "/path/to/export"
   reasoning_model = true
   binary_reward = true
   language_reward_weight = 0.0
   ```
   Split orchestrator config: `[[train.env]]` and `[train.env.args]`.
   - `reasoning_model`: when true, an answer without closed reasoning scores 0.
   - `binary_reward`: 1.0 only for a full score (default); false gives the scorer's raw value.
   - `language_reward_weight`: above 0 scales the reward by the `language_reward` package from the
     OpenEuroLLM prime-rl fork (`envs/language_reward`, needs its fastText model). Untested here.

All arguments: [REFERENCE.md](REFERENCE.md) and the [environment README](../envs/rlvr_taskgen_env/README.md).

## How it lines up with OpenEuroLLM

### Prime-RL environment

- No system message by default. The answer-format instruction is at the end of the user message.
- Truncated or unterminated thinking scores 0 (as `is_unterminated` in prime-rl).
- `dataset_path` and its alias `dataset_name`; `num_train_examples` keeps the first k rows.
- Faults in rebuilding an item are reported as the `item_error` metric, separate from `score_error`
  (the scorer raised on the model's answer) and `raw_score`.
- Every row carries `info.lang` and `info.task`, so results can be split per language and per task.

### Data policy

- The default task set uses only sources with licences on this allow-list: Apache-2.0, MIT,
  BSD-2-Clause, BSD-3-Clause, ISC, CC0-1.0, CC-BY-4.0, CDLA-Permissive-2.0. Tasks with an `unknown`
  or other licence are outside it. Table: [REFERENCE.md](REFERENCE.md).
- Wording provenance is kept per template file and copied into the manifest: drafter model, judge
  model and reviewer. Drafters: `mistralai/Mistral-Medium-3.5-128B` and
  `mistralai/Mistral-Large-3-675B-Instruct-2512`. Judge: `Qwen/Qwen3-235B-A22B-Instruct-2507`
  (a different model family from the drafters). How the wording is drafted and checked:
  [WORDING.md](../WORDING.md).
- One Llama-related source is known: most rows of `codeio` come from files selected by a classifier
  trained on Llama3 labels. The environment refuses `codeio`, so it is never served. No other is known,
  but the drafters' training data is not published, so that cannot be proven.
- In every non-English template file, `drafted_by` names one of the two Mistral models above.

### Language codes

- OpenEuroLLM's target-language list has `no` (Norwegian). This repo has `nb` (Norwegian Bokmål) and
  `nn` (Norwegian Nynorsk), the two written forms of Norwegian, each with its own wording. `no` is
  accepted as an alias of `nb`: same items, rows carry `info.lang="no"` and `info.wording_lang="nb"`.
  `languages="all"` has `nb` and `nn`, not `no`.

## Limits

Wording is unreviewed by native speakers, five languages get the English answer instruction, and
more: [LIMITS.md](LIMITS.md).

## Open questions for OpenEuroLLM

1. Which difficulty settings suit Prelude? The defaults are upstream's.
