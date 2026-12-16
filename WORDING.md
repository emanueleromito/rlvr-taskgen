# Wording harness

How task wording gets into languages nobody on the team reads. Script:
`rlvr_tools/wording_harness.py`. Contract and traps: `I18N.md`.

## What it does

For one task and a list of languages, each language is handled on its own:

1. **Draft.** The model rewrites `en.yaml` in the target language. The prompt includes the
   task notes from `rlvr_tools/wording_tasks/<task>.yaml` (what the solver must do, which
   verbs are wrong), written in English by whoever converts the task.
2. **Structure check (local, no model).** Same keys, same list lengths, same `{placeholders}`
   (T1, T2). Items in a list are not near-duplicates (same apart from case, punctuation, spacing),
   unless English has the same pair. Strings are not left in English (T9).
3. **Back-translation.** A fresh request translates the draft back to English, literally.
4. **Judge.** A fresh request sees, for each string, the English, the draft and the
   back-translation, plus the string rendered with the sample values from the task file, so
   grammar around the value (case endings, articles, agreement) can be checked. A sample value
   written `{ref: <key>, args: {...}}` is rendered from that key of the same draft (v2.2), for
   slots filled by another template string (e.g. `base_conversion` base names); a plain English
   value there makes the judge flag "English word in the sentence". It answers `ok` or a reason: the instruction changed, something was
   added or lost, or the wording is unnatural.

   **Plurals (v2.3).** The draft and repair prompts explain ICU plural blocks
   (`{n, plural, one {# …} other {…}}`, see I18N.md T3) and list the language's CLDR categories
   and the required ones. Steps 2 and 6 check the block keys against that language
   (`compare(..., lang)`), and examples are rendered through `PluralStr`, so the judge sees the
   branch chosen for each sample value. Templates written before v2.3 have no blocks; re-drafting
   them changes the prompt, so the cache does not reuse old calls.
5. **Repair.** Flagged strings are re-drafted with the judge's reason. Only those strings go
   back through steps 2-4. At most `--rounds` rounds (default 2).
6. **Write** `reasoning_gym/i18n/templates/<task>/<lang>.yaml`, unless the final draft still
   fails the hard structure check (wrong keys, list length or `{placeholders}`, format spec
   included: `{n:1|r}` is not `{n}`). Such a draft would crash or change the task; it is only
   reported as flagged and no file is written. After writing, a smoke test generates 20 items
   with the file and scores each gold answer; if that crashes (e.g. a plural block on a word
   slot) or a gold answer scores below 1.0, the file is deleted and reported as flagged
   (`flags.smoke`). Otherwise the file has:

   ```yaml
   _meta:
     drafted_by: model:<hf-repo>@<sha> via openrouter/<provider> <date>
     reviewed_by: null        # a model check is not a review
     model_checked: pass      # or: flagged
     model_flags: null        # or: {path: judge's reason} still open after the last round
     notes: ...               # harness version, settings, which strings repair changed
     history:                 # grows, never rewritten; checked by check_templates.py
     - {event: draft, date: ..., by: ..., harness: wording_harness v2}
     - {event: repair, date: ..., round: 1, path: ..., from: ..., to: ..., reason: ...}
     - {event: model_check, date: ..., harness: ..., result: pass, open_flags: 0}
     - {event: human_review, date: ..., by: human:XX, result: accepted, changes: [...], note: ...}
   ```

Files where `reviewed_by` is set (a human read them) are skipped and never overwritten.

## What the signals are worth

- `model_checked: pass` means the model found nothing wrong with its own work. The drafter,
  back-translator and judge were the **same model** (Mistral Medium 3.5) in the first runs
  (since W1 the judge is Qwen3-235B; since 2026-12-15 the drafter is Mistral Large 3), so its blind spots
  show up in every step. Example: Slovenian `Oceni` ("evaluate", but also "grade") passed on
  the first run. A later run, with a judge prompt that asked for reasons, flagged the same
  "evaluate" verb in many languages.
- The judge is not stable: the same string can pass in one round and fail in the next.
- On low-resource languages the judge can loop or contradict itself (Maltese in the first
  `basic_arithmetic` run). Treat `flagged` there as "needs a person", not as a precise
  diagnosis.
- Repairs can bring two alternatives in a list close together (Slovenian
  `Izračunaj {expression}.` and `Izračunaj: {expression}.`). The exact-duplicate check
  are now caught by the near-duplicate check (a warning in
  `check_templates.py`, a flag the harness repairs).
- Only a native speaker makes a file **reviewed** (`reviewed_by: human:<initials>`). Export
  should filter on `reviewed_by`, or at least record which files had none.

## Rules

- Drafting models are open and their terms allow training on the output. Never Claude or
  Anthropic models, never Llama (T11). The script refuses those names.
- Claude Code does not write or fix wording itself. Fixes come from a human or from a model
  re-run.
- Only the template strings are sent to the API (header `X-Title: rlvr-taskgen`). No user or
  project data.

## Running it

```bash
# key: env OPENROUTER_API_KEY, or a JSON file plus a dotted path to the key
PYTHONPATH=".;_local/stubs" _local/venv/Scripts/python.exe rlvr_tools/wording_harness.py \
    --task basic_arithmetic --langs sl,de        # or --all (every release language but en)
    [--rounds 2] [--workers 6] [--key-file <auth.json> --key-path openrouter.key]
    [--judge-model <id> --judge-hf <repo>@<sha> --judge-provider <provider>]
```

## Second judge (different model family)

Steps 3 and 4 (back-translation and judge) can run on another model with `--judge-model`;
draft and repair stay on the drafting model. `_meta.notes` and the `model_check` history
event record the judge (`by: model:<repo>@<sha> via openrouter/<provider>`).

Checked 2026-12-15: `qwen/qwen3-235b-a22b-2507` = HF `Qwen/Qwen3-235B-A22B-Instruct-2507` @
`ac9c66cc9b46af7306746a9250f23d47083d689e`, Apache-2.0. The Qwen3 report (arXiv 2505.09388)
names Llama only as a comparison baseline; its distillation teachers are Qwen models (QwQ-32B,
Qwen2.5). Provider `deepinfra/fp8` (fp8 weights; DeepInfra terms: no ban on training on
output). Not Alibaba as provider (its terms limit training competing products, primary text
not read). Newer Qwen models (3.5, 3.8, 4) have no report we read: Llama use unknown.

```bash
    --judge-model qwen/qwen3-235b-a22b-2507 \
    --judge-hf Qwen/Qwen3-235B-A22B-Instruct-2507@ac9c66cc9b46af7306746a9250f23d47083d689e \
    --judge-provider deepinfra/fp8
```

Prints a table (status, strings repaired, open flags) and its SHA-256, and exits 1 if a
language errored. Afterwards run `rlvr_tools/run_checks.py` and
`rlvr_tools/check_cross_language.py` (with `--config` for each format of the task).

## Recording a human review

After a native speaker has read (and, if needed, edited) a file:

```bash
PYTHONPATH=".;_local/stubs" _local/venv/Scripts/python.exe rlvr_tools/review_templates.py \
    --task basic_arithmetic --lang sl --by human:XX [--note "..."]
```

It checks structure against English, diffs the strings against the committed version,
appends a `human_review` event (`accepted` or `edited`, with each change), sets
`reviewed_by` and prints the event and the file's SHA-256. No model is called.
`check_templates.py` fails if `reviewed_by` is a human with no matching `human_review` event.

## Files (all under `_local/out/`, never committed)

| Path | What |
|---|---|
| `llm_cache/<sha256>.json` | Request and response, keyed by the SHA-256 of the request. A re-run with the same inputs makes no calls and costs 0. |
| `llm_ledger.jsonl` | One line per call: tag, request hash, cache hit, served model, provider, tokens, cost. |
| `wording/<task>/<lang>.json` | Full trace for one language: every step, back-translations, verdicts, repairs before/after. |
| `wording/<task>/summary.txt` | The printed table. |

Changing any prompt, the model or the settings changes the request hash, so those calls run
again.

## Style notes (optional)

`rlvr_tools/wording_style/<lang>.md`, if present, is added to the draft and repair prompts.
Use it for what a reviewer has settled: register (tu/vous), preferred verbs, punctuation.
Write it from a native reviewer's notes, not from a model.

## Not yet done

- Two independent drafts per language, compared. At temperature 0 they can agree for no good
  reason.
- A majority-vote judge (3 calls, flag if any says no) to damp the unstable judge.
