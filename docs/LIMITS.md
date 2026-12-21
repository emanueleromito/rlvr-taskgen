# Limits

Counts come from `python rlvr_tools/gen_reference.py` and `python rlvr_tools/wording_status.py`.

## Wording

- **Non-English wording is unreviewed by native speakers.** Of 3,299 non-English template files,
  1 (Italian, `basic_arithmetic`) is read by a native speaker. 2,417 passed a model check (judge from
  a different model family than the drafter) and 881 are flagged. The default `min_level=2` leaves
  the flagged files out.
- **201 non-English files are missing**, so some (task, language) pairs have no rows. Details in
  `TODO.md`.
- **Six languages get the English answer-format instruction** at the default `min_level=2`: eu, ga,
  is, lv, mt, sk (their translations were flagged). The question itself is still in the row language.
- **Drafter training data is not published.** Drafts come from Mistral models, which publish no
  training data. One Llama-related source is known (`codeio`, refused by the environment, see below); that there is no
  other cannot be proven.

## Language codes

- OpenEuroLLM's target-language list has `no` (Norwegian). This repo has `nb` (Norwegian Bokmål) and
  `nn` (Norwegian Nynorsk), the two written forms of Norwegian. `no` is an alias of `nb`
  (`reasoning_gym.i18n.ALIASES`): same items, rows carry `info.lang="no"` and `info.wording_lang="nb"`.
  `languages="all"` gives 36 codes here (`nb` and `nn`, no `no`); OpenEuroLLM's list has 35. Asking
  for `no` and `nb` together raises.
- `language_reward` compares fastText labels of question and answer and does not read `info.lang`,
  so the alias does not change it. fastText labels Norwegian as `no` or `nn`; whether a Nynorsk
  question and an answer labelled `no` count as a match was not measured.

## Tasks

- **Difficulty is untested on Prelude.** Defaults are upstream's.
- **Default set: 87 of 106 tasks.** The others are left out because a source licence is not on the
  allow-list (this includes `ab` and `codeio` with an `unknown` source licence, `gsm_symbolic` under a
  custom Apple licence, and `acre`, GPL-3.0), because they are not converted, or for the two reasons
  below. Table in `REFERENCE.md`.
- **`codeio` is excluded**: the same seed gives different output across runs, so rows cannot be scored
  by regeneration. Most of its rows also come from files selected by a classifier trained on Llama3
  labels.
- **`arc_agi` is outside the default set**: its licence is allow-listed (Apache-2.0), but upstream's
  defaults load the public ARC-AGI-1 evaluation tasks next to the training tasks, and training on them
  would contaminate that benchmark. To use only the training tasks, request it with
  `task_configs={"arc_agi": {"use_eval": False}}`.
- **Eight tasks differ from upstream in English on purpose**, for a fix or for a licence. List and reasons
  in `CHANGES.md`. The model check of the `polynomial_equations` wording was run before a clause was
  removed from it, so its flags may be out of date.
- **English word list** (`words_en`): from Wikidata lexemes (CC0). It has no word frequencies, so rare words
  are in. Many of its entries cite an American Heritage Dictionary; whether words were taken from it was
  not established (`reasoning_gym/data/words_en/SOURCES.md`).
- **`figlet_font` fonts**: the BSD-3-Clause licence is stated for the FIGlet repository, not in each font.
- **`game_of_life_halting` oscillators**: only periods 2, 3, 4 and 6. Level 2 is mostly larger period-2
  patterns, and level 3 has only periods 3 and 6 (upstream had period 15).
- **Pinned hashes.** `isomorphic_strings`, `knight_swap`, `ransom_note` and `word_ladder` also iterate
  over sets of strings upstream. They now hash those strings as CPython does under `PYTHONHASHSEED=0`
  (`reasoning_gym/pinned_hash.py`), so they give the same items under any hash seed, equal to upstream
  under `PYTHONHASHSEED=0` (except `word_ladder`, which has another word list). This holds for 64-bit CPython with SipHash 1-3 (tested on 3.12; 3.10 uses
  SipHash 2-4, handled but not tested). On other builds upstream's order under seed 0 differs and so would the items.
- **`zebra_puzzles` is not converted** and needs `pycosat` (extra `zebra`), which does not build on
  Windows.
- **Gold answers.** `boxnet` and `rush_hour` carry no correct answer in their metadata. A correct
  answer scoring 1 is tested for them with solvers in `tests/test_boxnet_rush_hour_solutions.py`. `graph_color`,
  `propositional_logic` and `rubiks_cube` have an empty gold string, but a correct answer for them is
  tested.
- **Number answers.** Gold numbers are written in ASCII (`-`, digits, `.`, no digit grouping) in every
  language (checked on 5 items per task and language, `--seed 42`). The env layer retries a number answer once with a typographic
  minus (U+2212, U+2012, U+2013, U+FE63, U+FF0D) made `-` and no-break/thin-space grouping (U+00A0,
  U+202F, U+2009, groups of three) removed, and keeps the higher score. Decimal comma vs point is not
  touched: `3,5` for `3.5` scores what the task's scorer gives. Plain spaces and other grouping
  characters (`1.234`, `1'234`) are not normalised. `create_dataset` scoring is upstream's.

## Exports

- **An export is only valid with the code version that wrote it.** Scoring rebuilds each item from
  `info` (task, language, seed, size, index, config), so a changed task changes what a row means. The
  manifest records the package version and git commit, and the loader checks them.
