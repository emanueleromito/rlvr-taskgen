"""Per-task licence audit (`reasoning_gym/licences.yaml`) and the optional pycosat dependency."""

import builtins
import importlib
import sys
from pathlib import Path

import pytest

import reasoning_gym
from reasoning_gym.composite import CompositeConfig, DatasetSpec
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
    assert licence_of("word_ladder") == "CC-BY-SA-4.0"  # over CC0 (English list)
    assert licence_of("codeio") == "unknown"
    assert licence_of("acre") == "GPL-3.0"
    assert licence_of("sentence_reordering") == "CC-BY-2.0-FR"  # over public-domain-US
    assert licence_of("letter_counting") == "CC-BY-SA-4.0"
    assert dict(sources_of("sentence_reordering"))["tatoeba"] == "CC-BY-2.0-FR"
    assert licence_of("knights_knaves") == "MIT"
    assert licence_of("survo") == "MIT"
    for t in ("word_ladder", "acre", "sentence_reordering", "gsm_symbolic"):
        assert not is_allowlisted(t)
    for t in ("bf", "game_of_life_halting", "polynomial_multiplication"):
        assert is_allowlisted(t)


def _mix(*names):
    return {"datasets": [{"name": n, "weight": 1, "config": {}} for n in names]}


@pytest.mark.parametrize(
    "names, licence, allowed",
    [
        (("chain_sum", "leg_counting"), "Apache-2.0", True),
        (("chain_sum", "knights_knaves"), "MIT", True),
        (("chain_sum", "word_sorting"), "CC-BY-SA-4.0", False),
        (("chain_sum", "gsm_symbolic"), "LicenseRef-Apple", False),
    ],
)
def test_composite_takes_the_licence_of_what_it_mixes(names, licence, allowed):
    nested = {"datasets": [{"name": "composite", "weight": 1, "config": _mix(*names)}]}
    typed = CompositeConfig(datasets=[DatasetSpec(n, 1, {}) for n in names])
    for config in (_mix(*names), nested, typed):
        assert licence_of("composite", config) == licence
        assert is_allowlisted("composite", config) is allowed


def test_composite_without_usable_config_is_never_allowed():
    assert not is_allowlisted("composite")
    with pytest.raises(ValueError):
        sources_of("composite", {"datasets": []})
    with pytest.raises(KeyError):
        sources_of("composite", _mix("no_such_task"))


def test_allow_list_is_fixed():
    assert ALLOWED_LICENCES == {
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "CC0-1.0",
        "CC-BY-4.0",
        "CDLA-Permissive-2.0",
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
