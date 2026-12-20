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
  training data. No Llama-derived source is known, but that cannot be proven.

## Language codes

- OpenEuroLLM's target-language list has `no` (Norwegian). This repo has `nb` (Norwegian Bokmål) and
  `nn` (Norwegian Nynorsk), the two written forms of Norwegian, and no `no`. Which codes rows should
  carry is open, see `TODO.md`. `languages="all"` gives 36 codes here; OpenEuroLLM's list has 35.

## Tasks

- **Difficulty is untested on Prelude.** Defaults are upstream's.
- **Default set: 79 of 106 tasks.** The others are left out because a source licence is not on the
  allow-list (this includes 20 tasks with an `unknown` source licence and `acre`, GPL-3.0), because
  they are not converted, or for the two reasons below. Table in `REFERENCE.md`.
- **`codeio` is excluded**: same seed gives different output across runs, so rows cannot be scored by
  regeneration.
- **Five tasks need a fixed `PYTHONHASHSEED`** (`isomorphic_strings`, `knight_swap`,
  `polynomial_multiplication`, `ransom_note`, `word_ladder`): upstream iterates over sets of strings,
  so the same seed gives different items in different Python processes. They are outside the default
  set; when they are requested, the exporting and the training process must use the same value.
- **`zebra_puzzles` is not converted** and needs `pycosat` (extra `zebra`), which does not build on
  Windows.
- **Gold answers.** `boxnet` and `rush_hour` carry no correct answer in their metadata, so the
  positive reward path (a correct answer scores 1) is untested for them. `graph_color`,
  `propositional_logic` and `rubiks_cube` have an empty gold string, but a correct answer for them is
  tested.
- **Number answers.** Whether the scorer should accept the Unicode minus sign and no-break spaces in
  numbers is not decided.

## Exports

- **An export is only valid with the code version that wrote it.** Scoring rebuilds each item from
  `info` (task, language, seed, size, index, config), so a changed task changes what a row means. The
  manifest records the package version and git commit, and the loader checks them.
