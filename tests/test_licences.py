"""Per-task licence audit (`reasoning_gym/licences.yaml`) and the optional pycosat dependency."""

import builtins
import importlib
import sys
from pathlib import Path

import pytest

import reasoning_gym
from reasoning_gym.factory import DATASETS
from reasoning_gym.licences import ALLOWED_LICENCES, is_allowlisted, licence_of, sources_of, task_licences

ROOT = Path(__file__).resolve().parents[1]


def test_every_registered_task_has_an_entry():
    missing = sorted(set(DATASETS) - set(task_licences()))
    assert not missing, f"add these tasks to reasoning_gym/licences.yaml: {missing}"


def test_no_entry_for_unknown_task():
    assert not sorted(set(task_licences()) - set(DATASETS))


def test_repo_only_task_is_apache():
    assert sources_of("basic_arithmetic") == [("repo", "Apache-2.0")]
    assert licence_of("basic_arithmetic") == "Apache-2.0"
    assert is_allowlisted("basic_arithmetic")


def test_most_restrictive_source_wins():
    assert licence_of("word_ladder") == "unknown"  # words.csv has no recorded licence
    assert licence_of("acre") == "GPL-3.0"
    assert licence_of("sentence_reordering") == "CC-BY-2.0-FR"  # over public-domain-US
    assert licence_of("letter_counting") == "CC-BY-SA-4.0"
    assert dict(sources_of("sentence_reordering"))["tatoeba"] == "CC-BY-2.0-FR"
    assert licence_of("knights_knaves") == "MIT"
    assert licence_of("survo") == "MIT"
    for t in ("word_ladder", "acre", "sentence_reordering", "game_of_life_halting"):
        assert not is_allowlisted(t)


def test_allow_list_is_fixed():
    assert ALLOWED_LICENCES == {
        "Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC", "CC0-1.0", "CC-BY-4.0", "CDLA-Permissive-2.0"
    }


def test_unknown_task_raises():
    with pytest.raises(KeyError):
        sources_of("no_such_task")


def test_pyproject_version_matches_package():
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+

    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert meta["name"] == "rlvr-taskgen"
    assert meta["version"] == reasoning_gym.__version__


def test_sat_utils_imports_without_pycosat(monkeypatch):
    real_import = builtins.__import__

    def no_pycosat(name, *a, **k):
        if name == "pycosat":
            raise ImportError("No module named 'pycosat'")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_pycosat)
    monkeypatch.delitem(sys.modules, "pycosat", raising=False)
    mod = importlib.reload(importlib.import_module("reasoning_gym.logic.contrib.logic_puzzle.sat_utils"))
    with pytest.raises(ImportError, match=r"rlvr-taskgen\[zebra\]"):
        list(mod.itersolve([[1]]))
