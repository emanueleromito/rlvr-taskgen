# Fork notes

This repository is a fork of [Reasoning Gym](https://github.com/open-thought/reasoning-gym)
(Apache-2.0), started from upstream commit `1ac2f636792062624fcaa3a65dcf03772f79ca33`
(version 0.1.26.dev0). The upstream `LICENSE` and `NOTICE.txt` are kept unchanged.

## Purpose

Make the tasks multilingual: the same seed gives the same problem in every supported
language, with English output kept identical to upstream.

## Changes from upstream

Listed here as required by section 4(b) of the Apache License 2.0.

| Date | Change |
|---|---|
| 2026-12-15 | Added `rlvr_tools/` (survey and paper-fetch scripts) and this file. No upstream file modified. |
| 2026-12-15 | Added `I18N.md` and multilingual checks in `rlvr_tools/`. No upstream file modified. |
| 2026-12-15 | Added template loader `reasoning_gym/i18n/` (language list, `load_templates`, `validate_language`) and `tests/test_i18n.py`. Modified upstream `pyproject.toml`: `reasoning_gym/**/*.yaml` added to the hatch build `include` so template files ship with the package. |
| 2026-12-15 | Modified upstream `reasoning_gym/arithmetic/basic_arithmetic.py`: question wording moved, unchanged, to `reasoning_gym/i18n/templates/basic_arithmetic/en.yaml`; new config field `language` (default `"en"`). Same RNG calls, same English output. In `rlvr_tools/`: `--config` option for the identity check, lint skips `description=`/`help=` labels. |
| 2026-12-15 | `I18N.md`: documented the `language` option and the `_meta.drafted_by` format for API-served drafts. `rlvr_tools/check_templates.py` now also rejects Claude/Anthropic drafters (T11). No upstream file modified. |
| 2026-12-15 | Added `rlvr_tools/draft_templates.py` (drafts a template file through OpenRouter, checks it against English, records model/provider/date in `_meta`). Added drafts `reasoning_gym/i18n/templates/basic_arithmetic/it.yaml` and `sl.yaml` by Mistral Medium 3.5, unreviewed. `check_cross_language.py` gains `--config`. No upstream file modified. |
| 2026-12-15 | Added `rlvr_tools/wording_harness.py` and `WORDING.md` (draft, back-translation, judge, repair; cached and costed calls). `basic_arithmetic` drafted by Mistral Medium 3.5 through the harness for 34 release languages (33 new, `sl` re-drafted), all unreviewed; reviewed `it.yaml` untouched. New `_meta` fields `model_checked`, `model_flags`. No upstream file modified. |
| 2026-12-15 | Wording harness v2: task notes (`rlvr_tools/wording_tasks/`) in draft, judge and repair prompts; judge sees rendered examples; near-duplicate check in the harness and `check_templates.py`; `_meta.history` event log, checked against `reviewed_by`. Added `rlvr_tools/review_templates.py` (records a human review). Self-test extended. No upstream file modified; templates not re-drafted yet. |
| 2026-12-15 | Wording harness v2.1: `--judge-model/--judge-hf/--judge-provider` run back-translation and judge on a second model (checked: Qwen3-235B-A22B-Instruct-2507, see WORDING.md); judge recorded in `_meta.notes` and the `model_check` event; `drafted_by` now lists only draft/repair providers. No upstream file modified. |
| 2026-12-15 | Re-ran harness v2.1 on `basic_arithmetic`, 33 languages (draft/repair Mistral Medium 3.5, judge Qwen3-235B-A22B-Instruct-2507 via DeepInfra fp8): 19 pass, 15 flagged by the model check, all still unreviewed; `it.yaml` untouched. No upstream file modified. |
| 2026-12-15 | Converted 9 tasks to templates, English only: `count_bits`, `prime_factorization`, `count_primes`, `gcd`, `lcm`, `chain_sum`, `products`, `bitwise_arithmetic`, `fraction_simplification`. Question strings moved unchanged to `templates/<task>/en.yaml` (upstream spelling kept); new config field `language`; same RNG calls. English identity: 1800 items, 0 differing. Task notes in `rlvr_tools/wording_tasks/`. Lint now skips every bare string statement (an upstream stray string in `chain_sum.validate` is left as is, T12). `power_function` held back: decimal bases and `e` notation need the number policy (T4). |
| 2026-12-15 | Added `rlvr_tools/wording_status.py` and `rlvr_tools/wording_waves.yaml`: generate `WORDING_STATUS.md` (per wave and per task/language level, read from template `_meta`; `--check` flags a stale file). No upstream file modified. |
| 2026-12-15 | All 106 registered tasks assigned to waves W1-W9 in `rlvr_tools/wording_waves.yaml` (by what each needs: nothing new, number policy, word lists, math notation, name lists, or not translated); `wording_status.py` now fails if a task is in no wave or in two. No upstream file modified. |
| 2026-12-15 | Converted `base_conversion` to templates, English only (base names split into `source_*`/`target_*` so languages can inflect them; English identity 200 items, 0 differing). |
| 2026-12-15 | W2 harness run (draft/repair Mistral Medium 3.5, judge Qwen3-235B-A22B-Instruct-2507 via DeepInfra fp8) on 9 tasks x 35 languages: 280 pass, 35 flagged by the model check, all unreviewed (including `it`). `prime_factorization/lv` re-run with `--seed 43` after the judge looped to its token cap. Cost $0.466449. No upstream file modified. |
| 2026-12-15 | Harness v2.2: a sample value `{ref: <key>, args: {...}}` is rendered from that key of the same draft, so the judge's examples show the language's own wording in slots filled by another template. A first `base_conversion` run (v2.1, $0.251033; 9 pass, 25 flagged, 1 error) used English base names in the examples and is discarded, not committed. Self-test added. No upstream file modified. |
| 2026-12-15 | `base_conversion` harness run v2.2 (draft/repair Mistral Medium 3.5, judge Qwen3-235B-A22B-Instruct-2507 via DeepInfra fp8), 35 languages: 14 pass, 21 flagged by the model check, all unreviewed. Open flags: base names that do not take the case their slot needs; "identical to English" warnings where the word is the same (e.g. es/pt/gl/ca `hexadecimal`). Cost $0.123922. No upstream file modified. |
| 2026-12-15 | W3 conversion, English only: 20 game/puzzle/logic modules (sudoku, mini_sudoku, futoshiki, kakurasu, survo, n_queens, knight_swap, tower_of_hanoi, sokoban, rush_hour, jugs, tsumego, maze, puzzle24, countdown, cryptarithm, dice, circuit_logic, propositional_logic, rubiks_cube) get a `language` option and `templates/<task>/en.yaml` (strings moved unchanged). Upstream module constants `QUESTION_TEMPLATE`/`PROMPT_TEMPLATES`/`QUESTION_FORMAT` moved into the yaml; sokoban's unused `_prompt_templates` list removed (never reached the output). Answer formats the scorer parses stay English in code (tower_of_hanoi "Move disk X from Peg Y to Peg Z", sokoban L/D/U/R, rush_hour moves). English identity 20 tasks x 200 items, 0 differing. `number_sequence` moved to W9 (question has no prose). Checks: lint ignores snake_case identifiers, short all-caps diagram labels, `field_name=` and listed scorer-only functions; cross-language skips the gold score for tasks whose stored answer is None (counted as `no_gold`). |
