# Status

Updated 2026-12-17. Counts come from `rlvr_tools/wording_status.py`.

## Done

- **Core.** A `language` option on converted tasks, wording in
  `reasoning_gym/i18n/templates/<task>/<lang>.yaml`, plural forms by CLDR rules. Two checks run on
  every converted task: English output is identical to upstream, and the same seed gives the same
  problem in every language.
- **100 of 106 tasks converted.**
- **3,299 non-English template files**, model-drafted:
  - 2,417 passed the model check (a judge from a different model family);
  - 881 flagged by that check;
  - 1 reviewed by a native speaker (`basic_arithmetic`, Italian).
- **Models.**
  - Drafts: Mistral Medium 3.5, then Mistral Large 3 (apache-2.0).
  - Judge: Qwen3-235B-A22B-Instruct-2507 (apache-2.0).
- **Word data** for the word tasks:
  - word lists for 32 languages (wordfreq, FrequencyWords; CC BY-SA 4.0);
  - sentences from Tatoeba (CC BY 2.0 FR).
  - Credits are in `reasoning_gym/data/words/SOURCES.md` and `reasoning_gym/data/sentences/SOURCES.md`.
- **prime-rl environment** (`envs/rlvr_taskgen_env/`): rows are generated in-process, the
  reward is the task's own checker, flagged wording is left out by default. Export to jsonl
  with a manifest: `rlvr_tools/export_jsonl.py`. Tested with the verifiers version LumiOpen's
  prime-rl pins; not yet run in a real training job.
- **Checks** (`rlvr_tools/run_checks.py`): lint, template structure, English identity,
  cross-language scoring. They all pass. The test suite passes except 3 zebra_puzzles tests, which need `pycosat`; it does not build on Windows.

## Open

1. **Native review.** Only 1 of 3,299 files has been read by a native speaker. Every other file
   is unreviewed, and an export must filter or label them (`_meta.reviewed_by`).
2. **881 flagged files.** The judge's flags are noisy, so each one needs a person or a new draft (paid).
3. **32 files missing by accident**: the draft failed checks or the output was cut off.
   A new draft with a new seed would fix them (paid). The files:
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
4. **Converted but not yet drafted**: syllogism, knights_knaves, needle_haystack.
5. **Not converted.**
   - gsm_symbolic: 100 hand-written generators, and the source licence is unknown.
   - zebra_puzzles: `pycosat` does not build on Windows.
6. **prime-rl environment.**
   - The system prompt is translated (`templates/system_prompt/`) and chosen per row language;
     a language without a file at `min_level` gets English. Flagged after three drafts, so English
     is used there: eu, ga, is, lv, mt, sk. lt passed but kept "answer here" in English.
   - Not run in a real prime-rl job (no GPU here).
   - LumiOpen's `language_reward` can be switched on (`language_reward_weight`), but it is untested here.
   - The language-gap eval has run on Qwen3 0.6B/1.7B/4B in thinking mode.
     The gap is large at 0.6B, small at 1.7B and almost gone at 4B; not yet run on Prelude.
     Only 5 items per task and language, so gaps under about 0.1 are noise.
   - A GRPO comparison on Qwen3-0.6B-Base (same problems; English only, all languages, half English;
     two runs each) is in `experiments/multilingual-rl/`, with a report draft in `report/`.
     On the trained tasks English-only RL leaves the other languages 0.20 behind English and
     all-languages RL 0.02 behind, with the same English accuracy. On held-out tasks the gap does
     not change measurably. On GSM8K-X the other languages gain 0.14 and English does not drop.
   - Open in that experiment: the two runs per kind share the sampler seed (TRL starts vLLM with a
     fixed seed), so they are not independent; after multilingual RL the model reasons in English
     on almost every non-English prompt; the report builds with the IEEEtran class, which is not
     kept in the repo.
7. **Upstream English data with no recorded licence**: `words3to10.txt`, `words.csv`,
   `anagrams.jsonl`.
8. **Number answers.** Not decided: should the scorer accept the Unicode minus sign and no-break spaces?
9. **Upstream bug.** polynomial_equations rule 5 says "rounding down when ... 5 or greater". Most of
   that task's flags come from this line.
