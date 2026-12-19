# Changes from upstream

Notice of changes under Apache-2.0 section 4(b). Forked from upstream commit
`1ac2f636792062624fcaa3a65dcf03772f79ca33` (0.1.26.dev0); `LICENSE` and `NOTICE.txt` are unchanged.

- **Task modules** (100 tasks): English strings moved unchanged into `templates/<task>/en.yaml`,
  a `language` config field added (default `"en"`), and non-English code paths added (word lists,
  NFC answer normalisation). Small refactors in `arc/board_format.py`, sokoban, number_sorting,
  advanced_geometry, power_function and aiw; none changes the English output.
- **System prompt**: `SYSTEM_PROMPTS["default"]` from `reasoning_gym/utils.py` copied unchanged into
  `templates/system_prompt/en.yaml` so it can be translated; `utils.py` is unchanged.
- **New**: `reasoning_gym/i18n/`, `rlvr_tools/`, `envs/rlvr_taskgen_env/` (prime-rl environment),
  `tests/test_i18n*.py`, `tests/test_rlvr_env_rows.py`, `experiments/`, and data in
  `reasoning_gym/data/words/` (CC BY-SA 4.0) and `reasoning_gym/data/sentences/` (CC BY 2.0 FR;
  licences differ from the repo's, see each folder's `SOURCES.md`).
- **Also edited**: `pyproject.toml` (packages templates and data) and `README.md` (the part above the original README).
