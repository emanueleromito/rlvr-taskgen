"""Self-test: the multilingual checks catch the traps they claim to catch.

Run: <python> -m pytest rlvr_tools/test_checks.py -q
Fixtures in rlvr_tools/selftest/ are deliberately wrong.
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIX = HERE / "selftest"


def run(*args):
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, encoding="utf-8")
    return r.returncode, r.stdout


def test_lint_catches_prose_and_concatenation():
    code, out = run(HERE / "lint_i18n.py", FIX / "bad_task.py")
    assert code == 1
    assert "bad_task.py:6 L2" in out  # "There are " + n
    assert "bad_task.py:7 L1" in out  # f"How many {noun} are left over?"
    assert "bad_task.py:5 L3" in out  # rng.choice(templates)
    assert ":1 " not in out and ":8 " not in out  # docstring and raise message are ignored
    assert ":10 " not in out  # description= label is ignored
    assert ":11 " not in out  # snake_case identifier is not prose
    assert ":12 " not in out  # ' OUT' diagram label is not a sentence
    assert ":13 " not in out  # field_name= label is ignored
    assert ":14 " not in out  # short letter tokens are data, not prose
    assert ":16 " not in out  # enum member value is a label (T5)
    assert "bad_task.py:18 L1" in out  # same string in a plain class still fires
    assert ":19 " not in out and ":20 " not in out  # file name, mixed-case identifier
    assert ":21 " not in out  # 'box_' + colour builds an identifier, not a sentence
    assert ":22 " not in out  # answer-format name 'D days, HH:MM:SS'


def test_templates_catch_length_placeholder_llama_and_banned_language():
    code, out = run(HERE / "check_templates.py", "--root", FIX / "tpl")
    assert code == 1
    assert "it.yaml: drafted by 'llama'" in out
    assert "fr.yaml: drafted by 'claude'" in out  # fr.yaml is otherwise valid
    assert "list length 3 != English 4" in out
    assert "placeholders ['expr'] != English ['0']" in out
    assert "language 'ru' not allowed" in out


def test_near_duplicates_and_history():
    sys.path.insert(0, str(HERE))
    from check_templates import check_history, near_duplicates

    assert near_duplicates(["Calculate {x}.", "Calculate: {x}", "Solve {x}"]) == {1: 0}
    assert near_duplicates(["A {x}", "B {x}"]) == {}

    errs: list[str] = []
    check_history({"reviewed_by": None}, "ok", errs)  # history is optional
    check_history({"reviewed_by": "human:ER", "history": [{"event": "draft"}]}, "noreview", errs)
    check_history({"reviewed_by": None, "history": [{"event": "human_review", "by": "human:ER"}]}, "orphan", errs)
    check_history({"reviewed_by": None, "history": [{"event": "guess"}]}, "unknown", errs)
    check_history({"reviewed_by": "human:ER", "history": [{"event": "human_review", "by": "human:ER"}]}, "good", errs)
    joined = "\n".join(errs)
    assert "noreview" in joined and "orphan" in joined and "unknown" in joined
    assert "ok" not in [e.split(":")[0] for e in errs] and "good" not in joined


def test_placeholder_format_spec_must_match():
    sys.path.insert(0, str(HERE))
    from check_templates import compare

    errs: list[str] = []
    compare({"q": "Place {n} queen(s)."}, {"q": "Placer {n} dame{n:1|r}."}, "", errs, [])
    assert errs and "n:1|r" in errs[0]
    errs = []
    compare({"q": "Value {x:.2f}"}, {"q": "Valore {x:.2f}"}, "", errs, [])
    assert errs == []


def test_plural_blocks_checked_per_branch_and_language():
    sys.path.insert(0, str(HERE))
    from check_templates import compare

    def errs_for(en, other, lang):
        errs: list[str] = []
        compare({"q": en}, {"q": other}, "", errs, [], lang)
        return errs

    assert errs_for("Place {n} queen(s).", "Posiziona {n, plural, one {una regina} other {# regine}}.", "it") == []
    assert "two" in errs_for("Place {n} queen(s).", "Postavi {n, plural, one {# a} other {# b}}.", "sl")[0]
    assert "few" in errs_for("Place {n} queen(s).", "Posiziona {n, plural, one {# a} few {# b} other {# c}}.", "it")[0]
    # a placeholder only in one branch is missing from the other rendering (T2)
    assert errs_for("Put {n} on {b}.", "Metti {n, plural, one {# su {b}} other {# x}}.", "it")


def test_sample_refs_render_from_the_draft():
    sys.path.insert(0, str(HERE))
    from wording_harness import render_examples

    strings = {"q": "convert the {src} number", "src_bin": "binäre", "src_other": "Basis-{base}"}
    samples = [{"src": {"ref": "src_bin"}}, {"src": {"ref": "src_other", "args": {"base": 7}}}, {"src": "plain"}]
    assert render_examples(strings["q"], samples, strings) == [
        "convert the binäre number",
        "convert the Basis-7 number",
        "convert the plain number",
    ]
    assert render_examples(strings["q"], [{"src": {"ref": "missing"}}], strings) == []


def test_judge_prompt_counts_task_notes_as_required():
    sys.path.insert(0, str(HERE))
    from wording_harness import JUDGE_PROMPT

    notes = "About this task: the instruction must say the answer uses a decimal point.\n"
    for context in (notes, ""):
        p = JUDGE_PROMPT.format(name="German", context=context, items="{}")
        assert "text the notes ask for is required, not an addition" in p
        assert "never allow leaving out anything the English source says" in p
    assert notes in JUDGE_PROMPT.format(name="German", context=notes, items="{}")


def test_answer_tags_must_survive_translation():
    sys.path.insert(0, str(HERE))
    from check_templates import compare

    en = {"default": "Think, then reply:\n<answer>answer here</answer>\n"}
    errs: list[str] = []
    compare(en, {"default": "Pensa, poi rispondi:\n<answer>risposta qui</answer>\n"}, "", errs, [], "it")
    assert errs == []
    compare(en, {"default": "Pensa, poi rispondi:\n<risposta>risposta qui</risposta>\n"}, "", errs, [], "it")
    assert len(errs) == 1 and "tags" in errs[0]


def test_identity_check_allows_only_the_listed_differences():
    sys.path.insert(0, str(HERE))
    from check_english_identity import ROUNDING_CLAUSE, compare

    eq, mul, other = ("polynomial_equations", 0), ("polynomial_multiplication", 0), ("basic_arithmetic", 0)
    up = {eq: f"round{ROUNDING_CLAUSE}. answer 1", mul: "a", other: "x"}
    good = {eq: "round. answer 1", mul: "b", other: "x"}
    assert compare(up, up, good)[0] == []
    assert compare(up, up, {**good, eq: "round. answer 2"})[0] == [eq]  # only the clause may differ
    assert compare(up, up, {**good, eq: up[eq]})[0] == [eq]  # the clause must be gone
    assert compare(up, up, {**good, other: "y"})[0] == [other]
    assert compare(up, {**up, other: "z"}, {**good, other: "y"})[:2] == ([], ["basic_arithmetic"])


def test_cross_language_lang_filter_unit():
    sys.path.insert(0, str(HERE))
    from check_cross_language import select_languages

    assert select_languages(["en", "de", "fr"], None) == ["en", "de", "fr"]  # default: unchanged
    assert select_languages(["en", "de", "fr"], {"de"}) == ["de"]
    assert select_languages(["en", "de", "fr"], {"de", "fr"}) == ["de", "fr"]
    assert select_languages(["en", "de"], {"fr"}) == []  # no template in the requested language
    assert select_languages(["en"], {"en"}) == ["en"]


def test_cross_language_lang_filter_cli():
    # End-to-end on fast tasks at --n 1 (issue #1: local language-specific validation).
    # boxnet is a converted task with no de.yaml; basic_arithmetic has one.
    n_langs = len(list((HERE.parent / "reasoning_gym" / "i18n" / "templates" / "basic_arithmetic").glob("*.yaml")))
    # positive: unfiltered output is unchanged (no filter/coverage/MISSING lines)
    code, out = run(HERE / "check_cross_language.py", "--tasks", "basic_arithmetic", "--n", "1")
    assert code == 0 and f"items_checked={n_langs}" in out
    assert "filter_langs" not in out and "coverage" not in out and "MISSING" not in out
    # positive: filtered run reports the filter and the actual coverage
    code, out = run(HERE / "check_cross_language.py", "--tasks", "basic_arithmetic", "--n", "1", "--langs", "de")
    assert code == 0 and "items_checked=1" in out and "filter_langs=de" in out
    assert "coverage de: tasks=1 items=1" in out
    code, out = run(HERE / "check_cross_language.py", "--tasks", "basic_arithmetic", "--n", "1", "--langs", "de,fr")
    assert code == 0 and "items_checked=2" in out and "filter_langs=de,fr" in out
    assert "coverage de: tasks=1 items=1" in out and "coverage fr: tasks=1 items=1" in out
    # positive: a missing task/language combination is reported but does not fail the run
    code, out = run(HERE / "check_cross_language.py", "--tasks", "basic_arithmetic,boxnet", "--n", "1", "--langs", "de")
    assert code == 0 and "items_checked=1" in out and "MISSING boxnet/de: no template file" in out
    # negative: empty selector is an argparse error, not an unfiltered run
    code, _ = run(HERE / "check_cross_language.py", "--tasks", "basic_arithmetic", "--n", "1", "--langs", "")
    assert code == 2
    # negative: unknown code is an argparse error
    code, _ = run(HERE / "check_cross_language.py", "--tasks", "basic_arithmetic", "--n", "1", "--langs", "xx")
    assert code == 2
    # negative: a filtered run that checks 0 items fails instead of passing vacuously
    code, out = run(HERE / "check_cross_language.py", "--tasks", "boxnet", "--n", "1", "--langs", "de")
    assert code == 1 and "items_checked=0" in out and "checked 0 items" in out
    assert "MISSING boxnet/de: no template file" in out and "coverage de: tasks=0 items=0" in out
    code, out = run(HERE / "check_cross_language.py", "--tasks", "nope", "--n", "1", "--langs", "de")
    assert code == 1 and "checked 0 items" in out
    # negative: same for a --tasks-only filter (no --langs): no coverage lines, but no false PASS
    code, out = run(HERE / "check_cross_language.py", "--tasks", "nope", "--n", "1")
    assert code == 1 and "checked 0 items" in out and "coverage" not in out and "filter_langs" not in out
