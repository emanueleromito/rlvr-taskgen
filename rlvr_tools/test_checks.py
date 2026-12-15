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


def test_templates_catch_length_placeholder_llama_and_banned_language():
    code, out = run(HERE / "check_templates.py", "--root", FIX / "tpl")
    assert code == 1
    assert "it.yaml: drafted by 'llama'" in out
    assert "fr.yaml: drafted by 'claude'" in out  # fr.yaml is otherwise valid
    assert "list length 3 != English 4" in out
    assert "placeholders ['expr'] != English ['0']" in out
    assert "language 'ru' not allowed" in out
