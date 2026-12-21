# Changes from upstream

Notice of changes under Apache-2.0 section 4(b). Forked from upstream commit
`1ac2f636792062624fcaa3a65dcf03772f79ca33` (0.1.26.dev0); `LICENSE` is unchanged. `NOTICE.txt`
gains entries for ARC-AGI (Apache-2.0) and SynLogic (MIT), whose data or code upstream already uses.
The distribution is renamed `rlvr-taskgen` (0.2.0); the import package is still `reasoning_gym`.

- **Task modules** (100 tasks): English strings moved unchanged into `templates/<task>/en.yaml`,
  a `language` config field added (default `"en"`), and non-English code paths added (word lists,
  NFC answer normalisation). Small refactors in `arc/board_format.py`, sokoban, number_sorting,
  advanced_geometry, power_function and aiw; none changes the English output. `isomorphic_strings`,
  `knight_swap`, `ransom_note` and `word_ladder` use pinned string hashes (`reasoning_gym/pinned_hash.py`)
  where upstream iterates over sets of strings: same output as upstream under `PYTHONHASHSEED=0`, now
  also under any other hash seed.
- **English output changed on purpose** (listed in `INTENDED` in `rlvr_tools/check_english_identity.py`):
  - `polynomial_multiplication`: monomials and the `variables` metadata are sorted, so the same seed gives
    the same item under any `PYTHONHASHSEED`. The items differ from upstream's.
  - `polynomial_equations`: the clause "(rounding down when the 5th decimal place is 5 or greater)" is
    removed from rule 5 of the prompt, because the gold answers round to the nearest value. Nothing else
    changes.
  - `spell_backward`, `word_ladder`, `group_anagrams`, `figlet_font`, `bf`: English words come from
    `reasoning_gym/data/words_en/words_en.txt` (Wikidata lexemes, CC0-1.0, built by
    `rlvr_tools/build_english_words.py`). Upstream's lists have no usable licence and are removed:
    `words3to10.txt`, `words.csv`, `anagrams.jsonl`, `wordle_words.py`, and `holdout_words.txt`, which no
    code read. The items differ from upstream's.
  - `figlet_font` also uses only 13 fonts, those of the FIGlet distribution (BSD-3-Clause), because the
    other fonts in pyfiglet have no clear licence.
  - `game_of_life_halting`: the oscillators come from `reasoning_gym/data/oscillators.json`, found by
    `rlvr_tools/search_oscillators.py`, instead of LifeWiki (GFDL). Patterns too big for the grid are no
    longer picked (upstream crashed on the 6x6 line in a 7x7 grid). The items differ from upstream's.
- **System prompt**: `SYSTEM_PROMPTS["default"]` from `reasoning_gym/utils.py` copied unchanged into
  `templates/system_prompt/en.yaml` so it can be translated; `utils.py` is unchanged.
- **New**: `reasoning_gym/i18n/`, `rlvr_tools/`, `envs/rlvr_taskgen_env/` (prime-rl environment),
  `docs/`, `reasoning_gym/licences.py` and `licences.yaml` (licence of every task source, allow-list),
  `tests/test_i18n*.py`, `tests/test_rlvr_env*.py`, `tests/test_licences.py`, `experiments/`, and data in
  `reasoning_gym/data/words/` (CC BY-SA 4.0) and `reasoning_gym/data/sentences/` (CC BY 2.0 FR;
  licences differ from the repo's, see each folder's `SOURCES.md`).
- **Also edited**: `pyproject.toml` (distribution name and version, `pycosat` moved to the optional
  extra `zebra`, packages templates, data and `NOTICE.txt`), the source credit in the header of `games/survo.py`, `reasoning_gym/__init__.py` (`__version__`), the
  vendored `sat_utils.py` (lazy import of `pycosat`), `.github/workflows/tests.yml`, and
  `reasoning_gym/factory.py` (`create_dataset` maps a language alias such as `no` to its target code).
- **Removed**: the upstream `training/`, `eval/`, `examples/`, `notebooks/` and `assets/` folders, which
  nothing here uses, and `GALLERY.md` with its generator `scripts/generate_gallery.py`. `README.md` is
  rewritten: the upstream README body is dropped, upstream is credited and linked. `CONTRIBUTING.md` is
  rewritten for this fork. `.pre-commit-config.yaml` loses the excludes for removed paths, and
  `requirements-dev.txt` loses `openai` (used only by the removed `eval/`).
