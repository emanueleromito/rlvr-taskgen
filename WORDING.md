# Wording harness

How the non-English wording is drafted and checked. Script:
`rlvr_tools/wording_harness.py`. Template contract and traps: `I18N.md`.

## Steps (per task and language)

1. **Draft.** The drafting model translates `en.yaml`. The prompt includes the task notes in
   `rlvr_tools/wording_tasks/<task>.yaml`, written in English by whoever converted the task.
2. **Structure check** (local). The draft must have:
   - the same keys, list lengths and `{placeholders}` as English;
   - valid plural blocks;
   - no near-duplicate list items;
   - no strings left in English.
3. **Back-translation and judge.** A second model translates the draft back to English. It then
   judges each string, seeing the English, the draft, the back-translation and the string
   rendered with sample values. The judge also sees the task notes: text they ask for (for
   example an explanation of number notation) is not an addition, but nothing in the English
   source may be dropped.
4. **Repair.** Flagged strings are re-drafted with the judge's reason. There are at most 2 rounds.
5. **Write and smoke test.** The file is written only if it passes the structure check. Then 20
   items are generated and every gold answer must score 1.0. If not, the file is deleted.

Each file records its history in `_meta`:
- `drafted_by`: model, version, provider and date;
- `model_checked`: `pass` or `flagged`;
- `model_flags`: what the judge still objects to;
- `reviewed_by`: `null` until a native speaker has read the file;
- `history`: every event, appended and never rewritten. `clause_removed` marks a wrong clause deleted
  by hand in every language, with no new wording; the model check is not updated by it.

The harness never overwrites a file a human has reviewed.

## How far to trust the checks

- `model_checked: pass` means the models found nothing wrong. It is not a review.
- The judge is not stable: the same string can pass in one round and fail in the next. On small
  languages (mt, ga) it can loop or contradict itself. Read `flagged` as "needs a person".
- Only a native speaker makes a file reviewed (`reviewed_by: human:<initials>`).

## Rules

- Drafting and judging models must have open licences and terms that allow training on their
  output. Never Claude, never Llama-derived models. The scripts refuse those names.
- Claude Code never writes or fixes wording. Fixes come from a human or a model re-run.
- Only template strings are sent to the API.

## Running

```bash
PYTHONPATH=".;_local/stubs;rlvr_tools" _local/venv/Scripts/python.exe rlvr_tools/wording_harness.py \
    --task basic_arithmetic --langs sl,de [--seed 43] \
    --key-file <auth.json> --key-path openrouter.key \
    --judge-model qwen/qwen3-235b-a22b-2507 \
    --judge-hf Qwen/Qwen3-235B-A22B-Instruct-2507@ac9c66cc9b46af7306746a9250f23d47083d689e \
    --judge-provider deepinfra/fp8
```

Calls are cached by request. To retry a failed language, pass a new `--seed`. After a run,
run `rlvr_tools/run_checks.py`.

Record a native review (no model is called):

```bash
PYTHONPATH=".;_local/stubs" _local/venv/Scripts/python.exe rlvr_tools/review_templates.py \
    --task basic_arithmetic --lang sl --by human:XX [--note "..."]
```

Local outputs (`_local/out/`, never committed):
- `llm_cache/`: one file per request;
- `wording/<task>/<lang>.json`: the full trace for each language.

Optional: a style file `rlvr_tools/wording_style/<lang>.md` (register, preferred verbs) is added
to the prompts. Write it from a native reviewer's notes, not from a model.
