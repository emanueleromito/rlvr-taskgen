# Status

Updated 2026-12-21. Wording counts come from `rlvr_tools/wording_status.py`; licence, language and
argument tables from `rlvr_tools/gen_reference.py` (see `docs/REFERENCE.md`).

## Done

- **Core.** A `language` option on converted tasks, wording in
  `reasoning_gym/i18n/templates/<task>/<lang>.yaml`, plural forms by CLDR rules. Two checks run on
  every converted task: English output is identical to upstream (except eight tasks changed on purpose,
  see `CHANGES.md`), and the same seed gives the same problem in every language.
- **100 of 106 tasks converted.**
- **3,299 non-English template files**, model-drafted:
  - 2,417 passed the model check (a judge from a different model family);
  - 881 flagged by that check;
  - 1 reviewed by a native speaker (`basic_arithmetic`, Italian).
- **Models.**
  - Drafts: Mistral Medium 3.5, then Mistral Large 3 (apache-2.0).
  - Judge: Qwen3-235B-A22B-Instruct-2507 (apache-2.0).
- **Word data** for the word tasks:
  - an English list from Wikidata lexemes (CC0-1.0);
  - word lists for 32 other languages (wordfreq, FrequencyWords; CC BY-SA 4.0);
  - sentences from Tatoeba (CC BY 2.0 FR).
  - Credits are in `reasoning_gym/data/words/SOURCES.md` and `reasoning_gym/data/sentences/SOURCES.md`.
- **Package.** Distribution `rlvr-taskgen` 0.2.0 (import package `reasoning_gym`), not on PyPI.
  `pycosat` is optional (extra `zebra`, only for `zebra_puzzles`).
- **Licence scopes.** `reasoning_gym/licences.yaml` records the sources and licence of every task
  (2 of 106 tasks have an `unknown` source licence: `ab` and `codeio`; table in `docs/REFERENCE.md`). `licence_scope="allowlisted"`
  (default) keeps only tasks whose sources are all on the allow-list; `"all"` turns it off.
  The default task set is 87 of 106 tasks. `arc_agi` is left out because it loads the public
  ARC-AGI-1 evaluation tasks by default.
- **prime-rl environment** (`envs/rlvr_taskgen_env/`, its own README). The main path is an export
  with a manifest (`rlvr_tools/export_jsonl.py`) that the environment checks on load; rows can
  also be generated in-process. The reward is the task's own checker, binary by default; flagged
  wording is left out by default. The answer-format instruction goes in the user turn by default,
  and there is no system message. `codeio` (not deterministic) is refused. Tested with the verifiers version LumiOpen's
  prime-rl pins; not yet run in a real training job.
- **Checks** (`rlvr_tools/run_checks.py`): lint, template structure, English identity,
  cross-language scoring. They all pass. The test suite passes except 3 zebra_puzzles tests, which need `pycosat`; it does not build on Windows.
- **Experiments** (`experiments/multilingual-rl/`, report draft in `report/`).
  - Language-gap eval on Qwen3 0.6B/1.7B/4B in thinking mode: the gap is large at 0.6B, small at
    1.7B and almost gone at 4B. Only 5 items per task and language, so gaps under about 0.1 are noise.
  - GRPO comparison on Qwen3-0.6B-Base (same problems; English only, all languages, half English; two
    runs each). On the trained tasks English-only RL leaves the other languages 0.20 behind English
    and all-languages RL 0.02 behind, with the same English accuracy. On held-out tasks the gap does
    not change measurably. On GSM8K-X the other languages gain 0.14 and English does not drop.

## Open

The single list of open work is [docs/TODO.md](TODO.md). Limits: [docs/LIMITS.md](LIMITS.md).
Tables: [docs/REFERENCE.md](REFERENCE.md).
