"""Rows of the prime-rl environment (`envs/rlvr_taskgen_env`). No `verifiers` needed."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "envs" / "rlvr_taskgen_env"))

from rlvr_taskgen_env import final_answer  # noqa: E402
from rlvr_taskgen_env.rows import build_rows, entry_for, score, select  # noqa: E402

from reasoning_gym.factory import create_dataset  # noqa: E402

TASKS = [
    "basic_arithmetic",
    "spell_backward",
]  # spell_backward: word lists outside the allow-list, needs licence_scope="all"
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
    from rlvr_taskgen_env import rows as R

    from reasoning_gym.utils import SYSTEM_PROMPTS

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


# ---- language alias: `no` is `nb` ----


def test_alias_create_dataset_gives_target_items():
    no = create_dataset("basic_arithmetic", language="no", seed=42, size=4)
    nb = create_dataset("basic_arithmetic", language="nb", seed=42, size=4)
    assert no.config.language == "nb"
    assert [no[i] for i in range(4)] == [nb[i] for i in range(4)]


def test_alias_rows_equal_target_rows():
    no = build_rows(TASKS, ["no"], n=4, seed=42, min_level=1, shuffle=False, **ALL)
    nb = build_rows(TASKS, ["nb"], n=4, seed=42, min_level=1, shuffle=False, **ALL)
    assert len(no) == len(nb) > 0
    for a, b in zip(no, nb):
        assert (a["prompt"], a["question"], a["answer"]) == (b["prompt"], b["question"], b["answer"])
        assert a["info"]["lang"] == "no" and a["info"]["wording_lang"] == "nb"
        assert b["info"]["lang"] == "nb" and "wording_lang" not in b["info"]
        assert a["info"]["instruction_lang"] == b["info"]["instruction_lang"]
        assert {k: v for k, v in a["info"].items() if k not in ("lang", "wording_lang")} == {
            k: v for k, v in b["info"].items() if k != "lang"
        }


def test_alias_rows_score_and_regenerate():
    for r in build_rows(TASKS, ["no"], n=3, seed=42, min_level=1, **ALL):
        assert entry_for(r["info"])["question"] == r["question"]
        assert score(r["answer"], r["info"]) == 1.0
        assert score("definitely wrong", r["info"]) < 1.0


@pytest.mark.parametrize("langs", [["no", "nb"], "nb,no"])
def test_alias_with_target_raises(langs):
    with pytest.raises(ValueError, match="alias"):
        build_rows(TASKS, langs, n=1, seed=42, min_level=1, **ALL)


def test_all_languages_exclude_alias():
    assert "no" not in {lang for _, lang, _ in select(TASKS, "all", min_level=1, **ALL)}
    assert select(TASKS, ["no"], min_level=1, **ALL) == [
        (t, "no", lvl) for t, _, lvl in select(TASKS, ["nb"], min_level=1, **ALL)
    ]


# ---- number answers: typographic minus and no-break/thin-space grouping ----


def _arith_rows(lang="fr", n=20):
    return build_rows(["basic_arithmetic"], [lang], n=n, seed=42, min_level=1, shuffle=False)


def _group(gold, sep):
    sign, digits = ("-", gold[1:]) if gold.startswith("-") else ("", gold)
    head = len(digits) % 3 or 3
    return sign + digits[:head] + "".join(sep + digits[i : i + 3] for i in range(head, len(digits), 3))


def test_unicode_minus_accepted():
    neg = [r for r in _arith_rows() if r["answer"].startswith("-")]
    assert neg
    for r in neg:
        assert score(r["answer"], r["info"]) == 1.0
        for minus in ("−", "–"):
            assert score(minus + r["answer"][1:], r["info"]) == 1.0
            wrong = str(int(r["answer"]) - 1)
            assert score(minus + wrong[1:], r["info"]) == 0.0


@pytest.mark.parametrize("sep", [" ", " ", " "])
def test_grouped_digits_accepted(sep):
    big = [r for r in _arith_rows() if len(r["answer"].lstrip("-")) >= 4]
    assert big
    for r in big:
        assert score(_group(r["answer"], sep), r["info"]) == 1.0
        assert score(_group(str(int(r["answer"]) + 1), sep), r["info"]) == 0.0
        if r["answer"].startswith("-"):
            assert score("−" + _group(r["answer"], sep)[1:], r["info"]) == 1.0


def test_normalisation_leaves_other_answers_alone():
    from rlvr_taskgen_env.rows import normalise_number

    assert normalise_number("−5", "-5") == "-5"
    assert normalise_number("1 234", "1234") == "1234"
    assert normalise_number("-5", "-5") is None  # nothing to change
    assert normalise_number("1 23", "123") is None  # not a group of three
    assert normalise_number("x = −5", "-5") is None  # not only a number
    assert normalise_number("−abc", "-5") is None
    assert normalise_number("−5", "abc") is None  # gold is not a number
    assert normalise_number("1 234,5", "1234.5") == "1234,5"  # decimal mark is not touched


def test_text_answer_task_unaffected():
    for r in build_rows(["spell_backward"], ["fr"], n=3, seed=42, min_level=1, **ALL):
        assert score(r["answer"], r["info"]) == 1.0
        assert score("−" + r["answer"], r["info"]) < 1.0
