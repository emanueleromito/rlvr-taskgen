# Contributing

## Setup

Python 3.10 or newer. A virtual environment under `_local/` (git-excluded):

```bash
python -m venv _local/venv
_local/venv/Scripts/python.exe -m pip install -e ".[test]" -r requirements-dev.txt   # Linux/macOS: _local/venv/bin/python
```

Add `.[zebra]` for `zebra_puzzles` (needs `pycosat`). `pycosat` does not build on Windows: there,
put a stub `pycosat` module in `_local/stubs/` and add it to `PYTHONPATH`. The prime-rl environment
and its tests need `verifiers`, see [envs/rlvr_taskgen_env/README.md](envs/rlvr_taskgen_env/README.md).

## Checks and tests

```bash
PYTHONPATH=".;_local/stubs" _local/venv/Scripts/python.exe rlvr_tools/run_checks.py
PYTHONPATH=".;_local/stubs" _local/venv/Scripts/python.exe -m pytest tests -q -p no:cacheprovider --junitxml=_local/out/junit.xml
```

`run_checks.py` runs lint, template structure, English identity and cross-language scoring. Do not
run two of them at once: they write to a fixed output folder. pytest prints no totals here; count
from the XML. Without `pycosat`, three tests fail: the two `zebra_puzzles` tests and
`test_score_answer_consistency` (it builds every task). No other test may fail.

## Tasks and wording

- Read [I18N.md](I18N.md) before converting a task or touching a template: the contract (English
  identical to upstream, same seed gives the same problem in every language) and traps T1-T12.
- Wording is drafted and checked by the harness, see [WORDING.md](WORDING.md). Wording is never
  hand-written by a non-native speaker, nor by a model outside the harness.
- Native review is recorded with `rlvr_tools/review_templates.py` (WORDING.md). Native speakers
  who want to review a language are welcome.
- List new kinds of change from upstream in [CHANGES.md](CHANGES.md).
- Released versions are frozen. A change to the generated rows (wording, task code, data) goes
  into the next version, see [docs/VERSIONS.md](docs/VERSIONS.md).

Open work: [docs/TODO.md](docs/TODO.md).
