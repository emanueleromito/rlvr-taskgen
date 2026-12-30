# To do

## Run

- [ ] Run the environment once in a real prime-rl job (compute).
- [ ] Difficulty probe on the target model, to pick `task_configs` (compute).
- [ ] Language-gap eval on Prelude; the Qwen3 runs (0.6B, 1.7B, 4B, thinking mode) used 5 items per
      task and language, so gaps under about 0.1 are noise (compute).
- [ ] The answer-format text says "thinking step-by-step". Check it against no-think runs. The wording
      cannot be changed without a new drafted and checked template (paid).

## Data and licences

- [ ] `ab`: the prompt text follows a gist without a licence. New prompt text in every language (paid).
- [ ] `gsm_symbolic`: its generators match Apple's templates (custom licence). Needs new generators.
- [ ] `codeio`: decide whether to drop the 2,508 rows from CodeI/O (ODC-By, mostly unlabelled
      repositories, files selected by a classifier trained on Llama3 labels).
- [ ] The English word tasks stay off the allow-list because their other languages use CC BY-SA lists.
- [ ] `game_of_life_halting`: a longer oscillator search, for period 3-4 patterns that fit level 2 and
      longer periods at level 3.
- [ ] `acre` is GPL-3.0 (adapted from WellyZhang/ACRE): keep it out or replace it.
- [ ] Draft a data-review record per (task group, language) in OpenEuroLLM's format, and an RL recipe
      folder.

## Tasks

- [ ] `boxnet` scorer: a move to a square outside the grid raises `KeyError` instead of scoring.
- [ ] `polynomial_equations`: run the model check again now that the wrong rounding clause is gone (paid).
- [ ] Not converted: `codeio` (not deterministic), `composite`, `figlet_font`, `gsm_symbolic`
      (100 hand-written generators, custom Apple licence), `number_sequence`, `zebra_puzzles`
      (needs `pycosat`). No reason is recorded for `composite`, `figlet_font` and `number_sequence`.
- [ ] Converted but not drafted (English only): `acre`, `syllogism`, `knights_knaves`, `needle_haystack`
      (paid).

## Wording

- [ ] Native review per language. Only 1 of 3,299 non-English files is reviewed.
- [ ] Issue #1 known defects, tracked as expected failures by `rlvr_tools/test_issue1_regressions.py`
      (they pass once fixed; no template changed yet, fixes need native review or a new harness run, paid):
  - `string_splitting/de`: a repair removed the repeated-state stopping condition after the judge
    wrongly called it absent from the English source; the task notes omit it too. Source-fidelity
    defect only: every rule strictly decreases P = 4A+3B+3C+X+Y+Z, so repeated states are
    unreachable under the current rules and computed answers are unaffected (proven in
    `TestStringSplittingAnswerCorrectness`).
  - `number_sorting/de`: output example ## 2 differs from English although the notes require the
    examples unchanged; `number_format/de` keeps a recorded flag against the notes-required
    decimal-point explanation (judge prompt fixed in PR #4, not re-run).
  - `color_cube_rotation/de`: `{side}e` renders non-words (vornee, linkse, ...) in the side lines
    and one rotation instruction.
  - `game_of_life/de`: "1 Simulationsschritten" at the default `simulation_steps=1` (needs an ICU
    plural block).
  - `shortest_path/de`: recorded judge flag appears to be a false positive (singular verb agrees
    with the head noun "Folge"); needs native review.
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
- [ ] The five languages with an English answer-format instruction (eu, ga, is, lv, mt) need a
      translation that passes the check or a native one. Harness runs with seeds 4301 and 4302
      (`--rounds 4`) left all six then open flagged; seed 4303 (`--rounds 6`) passed sk only. In mt the
      drafts keep changing the task ("write a solution", "write a problem"). The judge has flagged a translated "answer here" (sk
      before, ga and is with seed 4301), although the task notes ask for it to be translated. `lt` passed but kept
      "answer here" in English; no harness check looks at that.
- [ ] `language_reward` (`language_reward_weight` > 0) is untested here.

## Experiment (`experiments/multilingual-rl/`)

- [ ] The two runs per kind share the sampler seed (TRL starts vLLM with a fixed seed), so they are not
      independent.
- [ ] After multilingual RL the model reasons in English on almost every non-English prompt.
- [ ] The report builds with the IEEEtran class, which is not kept in the repo.
