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
    assert "bad_task.py:6 L2" in out          # "There are " + n
    assert "bad_task.py:7 L1" in out          # f"How many {noun} are left over?"
    assert "bad_task.py:5 L3" in out          # rng.choice(templates)
    assert ":1 " not in out and ":8 " not in out  # docstring and raise message are ignored
    assert ":10 " not in out                       # description= label is ignored
    assert ":11 " not in out                       # snake_case identifier is not prose
    assert ":12 " not in out                       # ' OUT' diagram label is not a sentence
    assert ":13 " not in out                       # field_name= label is ignored
    assert ":14 " not in out                       # short letter tokens are data, not prose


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


def test_sample_refs_render_from_the_draft():
    sys.path.insert(0, str(HERE))
    from wording_harness import render_examples

    strings = {"q": "convert the {src} number", "src_bin": "binäre", "src_other": "Basis-{base}"}
    samples = [{"src": {"ref": "src_bin"}}, {"src": {"ref": "src_other", "args": {"base": 7}}}, {"src": "plain"}]
    assert render_examples(strings["q"], samples, strings) == [
        "convert the binäre number", "convert the Basis-7 number", "convert the plain number"]
    assert render_examples(strings["q"], [{"src": {"ref": "missing"}}], strings) == []
