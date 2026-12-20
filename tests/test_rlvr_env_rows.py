"""Rows of the prime-rl environment (`envs/rlvr_taskgen_env`). No `verifiers` needed."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "envs" / "rlvr_taskgen_env"))

from reasoning_gym.factory import create_dataset  # noqa: E402
from rlvr_taskgen_env import final_answer  # noqa: E402
from rlvr_taskgen_env.rows import build_rows, entry_for, score, select  # noqa: E402

TASKS = ["basic_arithmetic", "spell_backward"]  # spell_backward: word lists outside the allow-list, needs licence_scope="all"
ALL = {"licence_scope": "all"}
LANGS = ["en", "it", "fi"]


def test_rows_are_deterministic():
    a = build_rows(TASKS, LANGS, n=4, seed=42, min_level=1, **ALL)
    b = build_rows(TASKS, LANGS, n=4, seed=42, min_level=1, **ALL)
    assert a == b
    assert len(a) == len(TASKS) * len(LANGS) * 4


def test_english_matches_create_dataset():
    rows = build_rows(TASKS, ["en"], n=4, seed=42, shuffle=False, **ALL)
    for r in rows:
        ds = create_dataset(r["info"]["task"], seed=42, size=4)
        assert r["question"] == ds[r["info"]["idx"]]["question"]


def test_same_idx_same_problem_across_languages():
    rows = build_rows(["basic_arithmetic"], LANGS, n=4, seed=42, min_level=1, shuffle=False)
    by_idx = {}
    for r in rows:
        by_idx.setdefault(r["info"]["idx"], set()).add(r["answer"])
    assert all(len(golds) == 1 for golds in by_idx.values())


def test_entry_for_rebuilds_question():
    for r in build_rows(TASKS, LANGS, n=3, seed=7, min_level=1, **ALL):
        assert entry_for(r["info"])["question"] == r["question"]


def test_gold_scores_one():
    for r in build_rows(TASKS, LANGS, n=3, seed=42, min_level=1, **ALL):
        assert score(r["answer"], r["info"]) == 1.0
        assert score("definitely wrong", r["info"]) < 1.0


def test_min_level_filter():
    low = select(TASKS, LANGS, min_level=1, **ALL)
    high = select(TASKS, LANGS, min_level=2, **ALL)
    assert set(high) <= set(low)
    assert all(lvl >= 2 for _, _, lvl in high)
    assert ("basic_arithmetic", "en", 4) in high


@pytest.mark.parametrize("lang", ["ru", "ka", "xx"])
def test_non_release_language_raises(lang):
    with pytest.raises(ValueError):
        select(TASKS, [lang], **ALL)


def test_final_answer_strips_reasoning():
    msg = [{"role": "assistant", "content": "<think>3+4</think><answer>7</answer>"}]
    assert final_answer(msg) == "<answer>7</answer>"
    assert final_answer([{"role": "assistant", "content": "<think>never closed"}]) is None


def test_system_prompt_english_template_is_upstream():
    from reasoning_gym.i18n import load_templates
    from reasoning_gym.utils import SYSTEM_PROMPTS

    assert load_templates("system_prompt", "en")["default"] == SYSTEM_PROMPTS["default"]


def test_system_prompt_auto_english_and_fallback(tmp_path, monkeypatch):
    from reasoning_gym.utils import SYSTEM_PROMPTS

    from rlvr_taskgen_env import rows as R

    assert R.system_prompt_for("en") == (SYSTEM_PROMPTS["default"], "en")
    assert R.system_prompt_for("it", "en") == (SYSTEM_PROMPTS["default"], "en")
    assert R.system_prompt_for("it", None) == (None, None)
    assert R.system_prompt_for("it", "Be brief.") == ("Be brief.", "custom")
    # a language with no system_prompt file falls back to English
    monkeypatch.setattr(R, "file_level", lambda task, lang: 0)
    assert R.system_prompt_for("it") == (SYSTEM_PROMPTS["default"], "en")


def test_rows_have_prompt_column():
    from reasoning_gym.utils import SYSTEM_PROMPTS

    # default: no system message, instruction after the question and a blank line
    rows = build_rows(["basic_arithmetic"], ["en"], n=3, seed=42, min_level=1)
    for r in rows:
        assert r["prompt"] == [{"role": "user", "content": r["question"] + "\n\n" + SYSTEM_PROMPTS["default"].strip()}]
        assert r["info"]["answer_instruction"] == "user"
        assert r["info"]["instruction_lang"] == "en"
        assert r["info"]["system_prompt_lang"] is None
        assert r["info"]["licence"] == "Apache-2.0"
    # legacy "auto": instruction as the system message
    rows = build_rows(["basic_arithmetic"], ["en"], n=3, seed=42, min_level=1, system_prompt="auto")
    for r in rows:
        assert r["prompt"] == [
            {"role": "system", "content": SYSTEM_PROMPTS["default"]},
            {"role": "user", "content": r["question"]},
        ]
        assert r["info"]["system_prompt_lang"] == "en"
    rows = build_rows(["basic_arithmetic"], ["en"], n=3, seed=42, min_level=1, answer_instruction="none")
    assert all(r["prompt"] == [{"role": "user", "content": r["question"]}] for r in rows)
