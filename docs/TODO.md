# To do

Items marked (paid) need an API run; (compute) need GPUs.

## Decide

- [ ] `nb`/`nn` (Bokmål and Nynorsk, this repo) vs `no` (Norwegian, OpenEuroLLM's list). Which codes should rows carry?
- [ ] Number answers: should the scorer accept the Unicode minus sign and no-break spaces, per language?
- [ ] Stale upstream files: `CONTRIBUTING.md` (mentions `eval/r1/`, a path that no longer exists),
      `GALLERY.md`, `scripts/` (`generate_gallery.py`, `debug_curricula.py`, `hf_dataset`), the `training/evaluations`
      exclude in `.pre-commit-config.yaml`.

## Run

- [ ] Run the environment once in a real prime-rl job (compute).
- [ ] Difficulty probe on the target model, to pick `task_configs` (compute).
- [ ] Language-gap eval on Prelude; the Qwen3 runs (0.6B, 1.7B, 4B, thinking mode) used 5 items per
      task and language, so gaps under about 0.1 are noise (compute).
- [ ] The answer-format text says "thinking step-by-step". Check it against no-think runs. The wording
      cannot be changed without a new drafted and checked template (paid).

## Data and licences

- [ ] Record source and licence for each source that is `unknown` in `reasoning_gym/licences.yaml`.
      Start with the ARC data in the `arckit` package (`arc_agi`). Then: `words3to10.txt`, `words.csv`,
      `anagrams.jsonl`, `in_the_year_2889.txt`, `wordle_words.py`, `codeio.jsonl.gz`, pyfiglet fonts,
      the SynLogic-adapted code, the VictorTaelin A::B gist, the conwaylife oscillator patterns and
      the hand-written `gsm_symbolic` generators.
- [ ] `acre` is GPL-3.0 (adapted from WellyZhang/ACRE): keep it out or replace it.
- [ ] Draft a data-review record per (task group, language) in OpenEuroLLM's format, and an RL recipe
      folder.

## Tasks

- [ ] Fix the upstream set iteration in the five hash-seed tasks, or keep them excluded.
- [ ] Correct-answer tests for `boxnet` and `rush_hour`.
- [ ] Upstream bug: `polynomial_equations` rule 5 says "rounding down when ... 5 or greater". Most of
      that task's flags come from this line.
- [ ] Not converted: `codeio` (not deterministic), `composite`, `figlet_font`, `gsm_symbolic`
      (100 hand-written generators, unknown source licence), `number_sequence`, `zebra_puzzles`
      (needs `pycosat`). No reason is recorded for `composite`, `figlet_font` and `number_sequence`.
- [ ] Converted but not drafted (English only): `acre`, `syllogism`, `knights_knaves`, `needle_haystack`
      (paid).

## Wording

- [ ] Native review per language. Only 1 of 3,299 non-English files is reviewed.
- [ ] 881 flagged files. The judge's flags are noisy: each needs a person or a new draft (paid).
- [ ] 201 non-English files do not exist (100 converted tasks x 35 languages = 3,500 possible).
  - 140: the four undrafted tasks above.
  - 21: word tasks in ga, mt and nn (no word list for those languages).
  - 8: `caesar_cipher`.
  - 32 missing by accident (the draft failed checks or the output was cut off). A new draft with a new
    seed would fix them (paid):
    - aiw: hu ro
    - boxnet: de es mt sq
    - calendar_arithmetic: de nb sv
    - coin_flip: bs cs ga hr
    - countdown: is
    - course_schedule: hr
    - family_relationships: da lt
    - leg_counting: gl is mt ro
    - letter_counting: lv
    - mahjong_puzzle: pl ro sq
    - manipulate_matrix: sk
    - number_format: fi
    - quantum_lock: sv
    - self_reference: mt
    - sentence_reordering: lv uk
    - simple_integration: sv
- [ ] The six languages with an English answer-format instruction (eu, ga, is, lv, mt, sk) need a
      translation that passes the check or a native one. `lt` passed but kept "answer here" in English.
- [ ] `language_reward` (`language_reward_weight` > 0) is untested here.

## Experiment (`experiments/multilingual-rl/`)

- [ ] The two runs per kind share the sampler seed (TRL starts vLLM with a fixed seed), so they are not
      independent.
- [ ] After multilingual RL the model reasons in English on almost every non-English prompt.
- [ ] The report builds with the IEEEtran class, which is not kept in the repo.
